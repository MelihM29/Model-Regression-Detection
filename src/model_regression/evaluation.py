"""Bounded async evaluation of the production feature and an explicit LLM judge."""

import asyncio
import hashlib
import json
from collections.abc import Callable
from datetime import UTC, datetime
from statistics import mean
from time import perf_counter
from typing import Any
from uuid import uuid4

from pydantic import TypeAdapter, ValidationError

from model_regression.async_client import AsyncMLCloudClient
from model_regression.classifier import build_messages, parse_classification
from model_regression.dataset import EmailDataset, dataset_fingerprint
from model_regression.errors import EvaluationError, InvalidModelOutputError, ProviderError
from model_regression.eval_models import (
    ENGINE_VERSION,
    CaseResult,
    EvalConfig,
    EvalRun,
    JudgeVerdict,
)
from model_regression.models import EmailInput, PromptConfig
from model_regression.prompts import prompt_fingerprint


def fingerprint(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def metrics(results: tuple[CaseResult, ...]) -> dict[str, Any]:
    n = len(results)
    if n == 0:
        raise EvaluationError("Cannot summarize an empty evaluation.")
    category_counts = {}
    for category in ("billing", "account", "technical", "general"):
        group = [r for r in results if r.case.expected_output.category == category]
        if group:
            correct = sum(r.category_match for r in group)
            category_counts[category] = {
                "count": len(group),
                "correct": correct,
                "accuracy": correct / len(group),
            }
    classifier_latencies = [r.classifier_latency_seconds for r in results]
    judge_latencies = [
        r.judge_latency_seconds for r in results if r.judge_latency_seconds is not None
    ]
    usage = {}
    for role in ("classifier", "judge"):
        completions = [getattr(r, role) for r in results]
        usage[role] = {}
        for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
            values = [getattr(c.usage, field) for c in completions if c is not None]
            reported = [v for v in values if v is not None]
            usage[role][field] = {
                "known_sum": sum(reported),
                "reported_requests": len(reported),
                "attempted_requests": n
                if role == "classifier"
                else sum(r.judge_latency_seconds is not None for r in results),
            }
    scores = [r.verdict.score for r in results if r.verdict is not None]
    passed = sum(r.passed for r in results)
    return {
        "cases": n,
        "passed": passed,
        "pass_rate": passed / n,
        "category_accuracy": sum(r.category_match for r in results) / n,
        "per_category": category_counts,
        "summary_mean_score": mean(scores) if scores else None,
        "summary_scored_cases": len(scores),
        "classifier_errors": sum(r.status == "classifier_error" for r in results),
        "judge_errors": sum(r.status == "judge_error" for r in results),
        "classifier_latency_mean_seconds": mean(classifier_latencies),
        "classifier_latency_p95_seconds": sorted(classifier_latencies)[
            max(0, (95 * n + 99) // 100 - 1)
        ],
        "judge_latency_mean_seconds": mean(judge_latencies) if judge_latencies else None,
        "tokens": usage,
    }


def select_cases(dataset: EmailDataset, case_ids: tuple[str, ...] | None):
    if case_ids is None:
        return dataset.cases
    if not case_ids or len(set(case_ids)) != len(case_ids):
        raise EvaluationError("Case selection must be nonempty and contain unique IDs.")
    if set(case_ids) - {c.id for c in dataset.cases}:
        raise EvaluationError("Case selection contains an unknown case ID.")
    return tuple(c for c in dataset.cases if c.id in set(case_ids))


def comparison_key(
    dataset: EmailDataset,
    case_ids: tuple[str, ...],
    config: EvalConfig,
    judge_prompt: PromptConfig,
    judge_model: str,
    *,
    base_url: str,
    verify_tls: bool,
) -> str:
    return fingerprint(
        {
            "engine": ENGINE_VERSION,
            "dataset": dataset_fingerprint(dataset),
            "cases": case_ids,
            "summary_pass_score": config.summary_pass_score,
            "judge_prompt": prompt_fingerprint(judge_prompt),
            "judge_model": judge_model,
            "endpoint": base_url,
            "verify_tls": verify_tls,
        }
    )


async def evaluate(
    prompt: PromptConfig,
    dataset: EmailDataset,
    *,
    client: AsyncMLCloudClient,
    judge_prompt: PromptConfig,
    config: EvalConfig | None = None,
    judge_model: str | None = None,
    case_ids: tuple[str, ...] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> EvalRun:
    """Run selected cases through the same messages and parser as classify_email.

    At most config.concurrency workers exist, each with at most one active request.
    Classification receives no reference labels. Known request/output failures are
    recorded per case; unexpected programming exceptions and cancellation propagate.
    """
    config = config or EvalConfig()
    if client.settings.model is None:
        raise EvaluationError("An explicit classifier model is required.")
    judge_model = judge_model or client.settings.model
    if not judge_model.strip():
        raise EvaluationError("The judge model cannot be blank.")
    if judge_prompt.few_shot_examples:
        raise EvaluationError("Judge prompts cannot contain classification few-shot examples.")
    selected = select_cases(dataset, case_ids)
    ids = tuple(c.id for c in selected)
    results: list[CaseResult | None] = [None] * len(selected)
    queue: asyncio.Queue[int] = asyncio.Queue()
    for index in range(len(selected)):
        queue.put_nowait(index)
    started_at = datetime.now(UTC)
    started = perf_counter()

    async def run_case(index: int) -> CaseResult:
        case = selected[index]
        classifier = None
        output = None
        classifier_error = None
        call_started = perf_counter()
        try:
            classifier = await client.complete(
                build_messages(EmailInput(text=case.input), prompt),
                prompt.generation,
                deadline_seconds=config.request_deadline_seconds,
            )
            if classifier.error:
                raise InvalidModelOutputError(classifier.error)
            output = parse_classification(classifier.raw_text or "")
        except (ProviderError, InvalidModelOutputError) as exc:
            classifier_error = str(exc)
        classifier_latency = perf_counter() - call_started
        category_match = output is not None and output.category == case.expected_output.category
        if classifier_error:
            return CaseResult(
                case=case,
                classifier=classifier,
                classifier_latency_seconds=classifier_latency,
                classifier_error=classifier_error,
                category_match=False,
                passed=False,
                status="classifier_error",
            )
        assert output is not None
        judge = None
        verdict = None
        judge_error = None
        call_started = perf_counter()
        try:
            judge = await client.complete(
                [
                    {"role": "system", "content": judge_prompt.system_prompt},
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "email": case.input,
                                "reference_summary": case.expected_output.summary,
                                "candidate_summary": output.summary,
                            },
                            ensure_ascii=False,
                        ),
                    },
                ],
                judge_prompt.generation,
                model=judge_model,
                response_schema=JudgeVerdict.model_json_schema(),
                deadline_seconds=config.request_deadline_seconds,
            )
            if judge.error:
                raise InvalidModelOutputError(judge.error)
            try:
                verdict = JudgeVerdict.model_validate_json(judge.raw_text or "")
            except ValidationError as exc:
                raise InvalidModelOutputError(
                    "Judge output must contain only an integer score (1-5) and a brief reason."
                ) from exc
        except (ProviderError, InvalidModelOutputError) as exc:
            judge_error = str(exc)
        return CaseResult(
            case=case,
            output=output,
            classifier=classifier,
            classifier_latency_seconds=classifier_latency,
            judge=judge,
            judge_latency_seconds=perf_counter() - call_started,
            judge_error=judge_error,
            verdict=verdict,
            category_match=category_match,
            passed=category_match
            and verdict is not None
            and verdict.score >= config.summary_pass_score,
            status="judge_error" if judge_error else "scored",
        )

    completed_count = 0

    async def worker() -> None:
        nonlocal completed_count
        while True:
            try:
                index = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            results[index] = await run_case(index)
            completed_count += 1
            if on_progress:
                on_progress(completed_count, len(selected))

    async with asyncio.TaskGroup() as group:
        for _ in range(min(config.concurrency, len(selected))):
            group.create_task(worker())
    completed = tuple(r for r in results if r is not None)
    assert len(completed) == len(selected)
    dataset_sha = dataset_fingerprint(dataset)
    judge_sha = prompt_fingerprint(judge_prompt)
    return EvalRun(
        id=str(uuid4()),
        started_at=started_at,
        finished_at=datetime.now(UTC),
        duration_seconds=perf_counter() - started,
        prompt_version=prompt.version,
        prompt_sha256=prompt_fingerprint(prompt),
        prompt_snapshot=TypeAdapter(PromptConfig).dump_python(prompt, mode="json"),
        dataset_version=dataset.version,
        dataset_sha256=dataset_sha,
        synthetic=dataset.provenance.origin == "ai_generated_synthetic",
        fully_human_approved=all(c.human_review.status == "approved" for c in selected),
        case_ids=ids,
        model=client.settings.model,
        judge_model=judge_model,
        judge_prompt_sha256=judge_sha,
        judge_prompt_snapshot=TypeAdapter(PromptConfig).dump_python(judge_prompt, mode="json"),
        base_url=str(client.settings.base_url),
        verify_tls=client.settings.verify_tls,
        config=config,
        comparison_key=comparison_key(
            dataset,
            ids,
            config,
            judge_prompt,
            judge_model,
            base_url=str(client.settings.base_url),
            verify_tls=client.settings.verify_tls,
        ),
        results=completed,
        metrics=metrics(completed),
    )
