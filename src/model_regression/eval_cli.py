"""Evaluation commands, offline history/comparison, and CI exit codes."""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from model_regression.async_client import AsyncMLCloudClient
from model_regression.comparison import compare_runs
from model_regression.configuration import load_eval_config
from model_regression.dataset import load_dataset
from model_regression.errors import EvaluationError
from model_regression.evaluation import comparison_key, evaluate, select_cases
from model_regression.prompts import load_prompt
from model_regression.report_cli import (
    add_report_command,
    add_reporting_options,
    emit_report,
    load_report_options,
)
from model_regression.run_store import RunStore
from model_regression.settings import MLCloudSettings


def add_evaluation_commands(commands: argparse._SubParsersAction) -> None:
    run = commands.add_parser(
        "evaluate", help="Evaluate the classifier and judge; save and compare"
    )
    run.add_argument("--prompt", type=Path, default=Path("prompts/v1.0.0.yaml"))
    run.add_argument(
        "--dataset", type=Path, default=Path("data/datasets/support_emails.v1.0.0.json")
    )
    run.add_argument("--judge-prompt", type=Path, default=Path("prompts/judge.v1.0.0.yaml"))
    run.add_argument("--judge-model", help="Explicit judge model ID; defaults to classifier model")
    run.add_argument(
        "--config",
        type=Path,
        help="Evaluation config; defaults to EVAL_CONFIG_PATH or config/evaluation.v1.json",
    )
    run.add_argument("--concurrency", type=int, help="Override the configured worker limit")
    run.add_argument("--case-id", action="append", help="Repeat to evaluate an explicit subset")
    run.add_argument("--require-reviewed", action="store_true")
    run.add_argument("--database", type=Path, default=Path("artifacts/evaluations.sqlite"))
    run.add_argument("--output-dir", type=Path, default=Path("artifacts/runs"))
    run.add_argument(
        "--baseline", help="Explicit stored baseline UUID; otherwise latest compatible run"
    )
    run.add_argument("--fail-on", choices=["warning", "critical"], default="critical")
    add_reporting_options(run)
    add_report_command(commands)
    history = commands.add_parser("history", help="List stored evaluation runs offline")
    history.add_argument("--database", type=Path, default=Path("artifacts/evaluations.sqlite"))
    compare = commands.add_parser("compare", help="Compare two stored run UUIDs offline")
    compare.add_argument("baseline")
    compare.add_argument("current")
    compare.add_argument("--database", type=Path, default=Path("artifacts/evaluations.sqlite"))


def offline_command(args: argparse.Namespace) -> int:
    store = RunStore(args.database)
    if args.command == "history":
        result = store.history()
    else:
        result = compare_runs(store.get(args.current), store.get(args.baseline))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def run_evaluation(args: argparse.Namespace, settings: MLCloudSettings) -> int:
    # Validate local inputs, alert settings, and baseline compatibility before inference.
    reporting_options = load_report_options(args)
    config = load_eval_config(args.config, concurrency=args.concurrency)
    dataset = load_dataset(args.dataset, require_reviewed=args.require_reviewed)
    prompt = load_prompt(args.prompt)
    judge_prompt = load_prompt(args.judge_prompt)
    store = RunStore(args.database)
    explicit = store.get(args.baseline) if args.baseline else None
    selected = select_cases(dataset, tuple(args.case_id) if args.case_id else None)
    expected_key = comparison_key(
        dataset,
        tuple(c.id for c in selected),
        config,
        judge_prompt,
        args.judge_model or settings.model,
        base_url=str(settings.base_url),
        verify_tls=settings.verify_tls,
    )
    if explicit and explicit.comparison_key != expected_key:
        raise EvaluationError("Explicit baseline is incompatible; no inference requests were sent.")
    if not all(c.human_review.status == "approved" for c in dataset.cases):
        print("Note: synthetic reference data have not been fully human-approved.", file=sys.stderr)
    if not args.judge_model or args.judge_model == settings.model:
        print(
            "Note: classifier and judge use the same model; judge bias is possible.",
            file=sys.stderr,
        )

    def progress(done: int, total: int) -> None:
        if done == 1 or done % 10 == 0 or done == total:
            print(
                f"Evaluation progress: {done}/{total} cases complete.", file=sys.stderr, flush=True
            )

    async def execute():
        async with AsyncMLCloudClient(settings) as client:
            return await evaluate(
                prompt,
                dataset,
                client=client,
                judge_prompt=judge_prompt,
                config=config,
                judge_model=args.judge_model,
                case_ids=tuple(args.case_id) if args.case_id else None,
                on_progress=progress,
            )

    run = asyncio.run(execute())
    baseline = explicit or store.previous(run)
    if baseline is not None:
        run = run.model_copy(update={"comparison": compare_runs(run, baseline)})
    output = store.save(run, args.output_dir)
    reporting = emit_report(run, store, reporting_options)
    print(
        json.dumps(
            {
                "run_id": run.id,
                **reporting,
                "json_report": str(output),
                "database": str(args.database),
                "model": run.model,
                "judge_model": run.judge_model,
                "metrics": run.metrics,
                "comparison": run.comparison,
                "baseline_status": "compared" if baseline else "first_compatible_run",
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    if (
        reporting["notification_status"] == "error"
        or run.metrics["classifier_errors"]
        or run.metrics["judge_errors"]
    ):
        return 1
    if reporting["drift"]["state"] == "slow_drift" and args.fail_on == "warning":
        return 3
    if run.comparison and (
        run.comparison["severity"] == "critical"
        or (args.fail_on == "warning" and run.comparison["severity"] == "warning")
    ):
        return 3
    return 0
