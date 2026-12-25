import asyncio
import json
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from model_regression.async_client import AsyncMLCloudClient
from model_regression.cli import main
from model_regression.comparison import compare_runs, exact_mcnemar, severity
from model_regression.dataset import load_dataset
from model_regression.errors import EvaluationError
from model_regression.eval_models import EvalConfig, EvalRun
from model_regression.evaluation import evaluate
from model_regression.models import GenerationConfig
from model_regression.prompts import load_prompt
from model_regression.run_store import RunStore

DATASET = Path("data/datasets/support_emails.v1.0.0.json")
JUDGE = Path("prompts/judge.v1.0.0.yaml")
IDS = ("email-0001", "email-0026", "email-0051", "email-0076")


def envelope(text, *, usage=True, finish="stop"):
    raw = {
        "id": "response-test",
        "model": "reported-model",
        "choices": [{"message": {"content": text}, "finish_reason": finish}],
    }
    if usage:
        raw["usage"] = {"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40}
    return raw


def successful_handler(dataset):
    lookup = {case.input: case for case in dataset.cases}

    def handle(request):
        body = json.loads(request.content)
        content = json.loads(body["messages"][-1]["content"])
        if "candidate_summary" in content:
            return httpx.Response(200, json=envelope('{"score":5,"reason":"Accurate."}'))
        case = lookup[content["email"]]
        return httpx.Response(200, json=envelope(case.expected_output.model_dump_json()))

    return handle


@pytest.fixture
def dataset():
    return load_dataset(DATASET)


def run_eval(settings, prompt, dataset, handler=None, **kwargs):
    async def execute():
        async with AsyncMLCloudClient(
            settings, transport=httpx.MockTransport(handler or successful_handler(dataset))
        ) as client:
            return await evaluate(
                prompt, dataset, client=client, judge_prompt=load_prompt(JUDGE), **kwargs
            )

    return asyncio.run(execute())


@pytest.fixture
def run(settings, prompt, dataset):
    return run_eval(settings, prompt, dataset, case_ids=IDS)


def test_full_dataset_and_roundtrip(settings, prompt, dataset):
    run = run_eval(settings, prompt, dataset)
    assert len(run.results) == 100
    assert run.metrics["pass_rate"] == 1
    assert run.metrics["category_accuracy"] == 1
    assert run.metrics["summary_mean_score"] == 5
    assert run.metrics["tokens"]["classifier"]["total_tokens"]["known_sum"] == 4000
    assert run.metrics["tokens"]["judge"]["total_tokens"]["known_sum"] == 4000
    assert run.fully_human_approved is False
    assert run.synthetic is True
    assert all(r.classifier.raw_text and r.verdict.score == 5 for r in run.results)
    assert run.results[0].classifier.reported_model == "reported-model"
    assert run.results[0].classifier_latency_seconds >= 0
    assert EvalRun.model_validate_json(run.model_dump_json()) == run
    assert settings.api_key.get_secret_value() not in run.model_dump_json()


def test_bounded_workers_actual_overlap_and_no_label_leak(settings, prompt, dataset):
    active = peak = 0
    handler = successful_handler(dataset)
    seen_models = []

    async def handle(request):
        nonlocal active, peak
        body = json.loads(request.content)
        content = json.loads(body["messages"][-1]["content"])
        if "candidate_summary" not in content:
            assert set(content) == {"email"}
            assert "expected_output" not in request.content.decode()
        seen_models.append(body["model"])
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.005)
        active -= 1
        return handler(request)

    run = run_eval(
        settings,
        prompt,
        dataset,
        handle,
        case_ids=IDS,
        judge_model="separate-judge",
        config=EvalConfig(concurrency=2),
    )
    assert peak == 2
    assert len(seen_models) == 8
    assert set(seen_models) == {"test-model", "separate-judge"}
    assert run.case_ids == IDS


@pytest.mark.parametrize(
    "text,finish",
    [
        ("not JSON", "stop"),
        ('{"category":"billing","summary":"cut', "length"),
        ('{"category":"other","summary":"No."}', "stop"),
        ("", "stop"),
    ],
)
def test_invalid_classifier_preserves_raw_and_skips_judge(settings, prompt, dataset, text, finish):
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(200, json=envelope(text, finish=finish))

    run = run_eval(settings, prompt, dataset, handle, case_ids=IDS[:1])
    r = run.results[0]
    assert len(calls) == 1
    assert r.classifier.raw_text == text
    assert not r.passed and not r.category_match
    assert r.status == "classifier_error"
    assert r.judge is None and r.verdict is None
    assert run.metrics["pass_rate"] == 0


@pytest.mark.parametrize("status", [401, 429, 500, 302])
def test_provider_error_is_per_case_and_sanitized(settings, prompt, dataset, status):
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(
            status, text="test-secret-never-print", headers={"Location": "https://untrusted.test"}
        )

    run = run_eval(settings, prompt, dataset, handle, case_ids=IDS)
    assert len(calls) == 4  # no retries or redirects
    assert run.metrics["classifier_errors"] == 4
    assert all(r.classifier is None and r.classifier_latency_seconds >= 0 for r in run.results)
    assert "test-secret-never-print" not in run.model_dump_json()


@pytest.mark.parametrize(
    "judge_output",
    [
        '{"score":6,"reason":"Bad."}',
        '{"score":"5","reason":"Bad."}',
        '{"score":true,"reason":"Bad."}',
        '{"score":5,"reason":"Bad.","extra":1}',
        '```json\n{"score":5,"reason":"Bad."}\n```',
    ],
)
def test_invalid_judge_is_error_not_fake_score(settings, prompt, dataset, judge_output):
    handler = successful_handler(dataset)

    def handle(request):
        content = json.loads(json.loads(request.content)["messages"][-1]["content"])
        if "candidate_summary" in content:
            return httpx.Response(200, json=envelope(judge_output))
        return handler(request)

    run = run_eval(settings, prompt, dataset, handle, case_ids=IDS[:1])
    r = run.results[0]
    assert r.category_match and not r.passed
    assert r.status == "judge_error" and r.verdict is None
    assert r.judge.raw_text == judge_output
    assert run.metrics["summary_mean_score"] is None
    assert run.metrics["judge_errors"] == 1


def test_wrong_category_still_judged_and_low_summary_fails(settings, prompt, dataset):
    calls = 0

    def handle(request):
        nonlocal calls
        calls += 1
        content = json.loads(json.loads(request.content)["messages"][-1]["content"])
        if "candidate_summary" in content:
            return httpx.Response(200, json=envelope('{"score":3,"reason":"Missing intent."}'))
        return httpx.Response(200, json=envelope('{"category":"general","summary":"Some text."}'))

    r = run_eval(settings, prompt, dataset, handle, case_ids=IDS[:1]).results[0]
    assert calls == 2
    assert r.status == "scored" and r.verdict.score == 3
    assert not r.category_match and not r.passed


@pytest.mark.parametrize(
    "usage",
    [
        None,
        {"prompt_tokens": -1},
        {"total_tokens": "40"},
        {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 30},
    ],
)
def test_unknown_usage_not_fabricated(settings, usage):
    raw = envelope("valid text")
    raw["usage"] = usage

    async def execute():
        async with AsyncMLCloudClient(
            settings, transport=httpx.MockTransport(lambda r: httpx.Response(200, json=raw))
        ) as client:
            return await client.complete([], GenerationConfig())

    result = asyncio.run(execute())
    assert result.usage.total_tokens is None
    assert result.usage_warning
    assert result.raw_text == "valid text"


def test_total_request_deadline(settings, prompt, dataset):
    async def slow(request):
        await asyncio.sleep(1)
        return httpx.Response(200, json=envelope("{}"))

    run = run_eval(
        settings,
        prompt,
        dataset,
        slow,
        case_ids=IDS[:1],
        config=EvalConfig(request_deadline_seconds=0.01),
    )
    assert run.metrics["classifier_errors"] == 1
    assert "timed out" in run.results[0].classifier_error
    assert run.duration_seconds < 0.5


@pytest.mark.parametrize("ids", [(), (IDS[0], IDS[0]), ("email-9999",)])
def test_invalid_selection_before_any_requests(settings, prompt, dataset, ids):
    def handle(request):
        pytest.fail("No request expected")

    with pytest.raises(EvaluationError):
        run_eval(settings, prompt, dataset, handle, case_ids=ids)


@pytest.mark.parametrize(
    "config",
    [
        {"concurrency": 0},
        {"summary_pass_score": 6},
        {"warning_delta": 0.09},
        {"critical_delta": -0.1},
        {"request_deadline_seconds": float("nan")},
    ],
)
def test_config_validation(config):
    with pytest.raises(ValidationError):
        EvalConfig(**config)


@pytest.mark.parametrize(
    "drop,expected",
    [
        (-0.5, "ok"),
        (0, "ok"),
        (0.03, "ok"),
        (0.0301, "warning"),
        (0.08, "warning"),
        (0.0801, "critical"),
    ],
)
def test_strict_percentage_point_thresholds(drop, expected):
    assert severity(-drop, EvalConfig()) == expected


def test_exact_paired_test():
    assert exact_mcnemar(0, 0) == 1
    assert exact_mcnemar(2, 0) == 0.5
    assert exact_mcnemar(8, 0) == pytest.approx(0.0078125)
    assert exact_mcnemar(3, 3) == 1


def changed_run(run, **updates):
    return run.model_copy(update={"id": "different-run", **updates})


def test_comparison_regressions_and_offsetting_improvements(run):
    cases = list(run.results)
    cases[0] = cases[0].model_copy(update={"passed": False, "category_match": False})
    baseline = run.model_copy(update={"results": tuple(cases)})
    cases = list(run.results)
    cases[1] = cases[1].model_copy(update={"passed": False, "category_match": False})
    current = changed_run(run, results=tuple(cases))
    comparison = compare_runs(current, baseline)
    assert comparison["pass_rate_delta"] == 0
    assert comparison["regressions"] == [IDS[1]]
    assert comparison["improvements"] == [IDS[0]]
    assert comparison["severity"] == "ok"
    assert comparison["flipped_cases"] == 2
    assert comparison["per_category"][run.results[1].case.expected_output.category]["delta"] == -1


def test_critical_comparison_uses_current_thresholds_and_actual_results(run):
    cases = list(run.results)
    cases[0] = cases[0].model_copy(update={"passed": False, "category_match": False})
    comparison = compare_runs(changed_run(run, results=tuple(cases)), run)
    assert comparison["severity"] == "critical"
    assert comparison["pass_rate_delta_percentage_points"] == -25
    assert comparison["statistical_test"]["significant_at_0_05"] is False


@pytest.mark.parametrize(
    "changes", [{"comparison_key": "other"}, {"case_ids": IDS[:1]}, {"results": ()}, {}]
)
def test_reject_incompatible_self_or_incomplete_runs(run, changes):
    current = run if not changes else changed_run(run, **changes)
    with pytest.raises(EvaluationError):
        compare_runs(current, run)


def test_comparison_compatibility_changes_only_scoring_not_candidate(
    settings, prompt, dataset, run
):
    new_prompt = replace(prompt, system_prompt=prompt.system_prompt + "\nBe concise.")
    candidate = run_eval(
        settings.model_copy(update={"model": "candidate-model"}),
        new_prompt,
        dataset,
        case_ids=IDS,
        judge_model=run.judge_model,
    )
    assert candidate.comparison_key == run.comparison_key
    changed_judge = run_eval(settings, prompt, dataset, case_ids=IDS, judge_model="new-judge")
    assert changed_judge.comparison_key != run.comparison_key
    changed_rule = run_eval(
        settings, prompt, dataset, case_ids=IDS, config=EvalConfig(summary_pass_score=3)
    )
    assert changed_rule.comparison_key != run.comparison_key


def test_sqlite_and_json_roundtrip_and_immutable_exports(run, tmp_path):
    store = RunStore(tmp_path / "runs.sqlite")
    assert store.previous(run) is None
    output = store.save(run, tmp_path / "exports")
    assert EvalRun.model_validate_json(output.read_text()) == run
    assert store.get(run.id) == run
    later = changed_run(run, started_at=run.finished_at)
    assert store.previous(later) == run
    with pytest.raises(EvaluationError):
        store.save(run, tmp_path / "exports")
    assert output.exists()
    assert store.history()[0]["id"] == run.id
    with store._connect() as db:
        assert db.execute("SELECT COUNT(*) FROM case_results").fetchone()[0] == 4
    with pytest.raises(EvaluationError):
        store.get("missing")


def test_history_skips_incompatible_more_recent_run(run, tmp_path):
    store = RunStore(tmp_path / "runs.sqlite")
    store.save(run, tmp_path / "exports")
    incompatible = changed_run(run, comparison_key="different")
    store.save(incompatible, tmp_path / "exports")
    assert store.previous(changed_run(run, id="third", started_at=run.finished_at)) == run


def test_cli_two_runs_auto_baseline_and_offline_compare(
    settings, dataset, tmp_path, monkeypatch, capsys
):
    handler = successful_handler(dataset)
    original = AsyncMLCloudClient.__init__

    def init(self, settings, **kwargs):
        original(self, settings, transport=httpx.MockTransport(handler))

    monkeypatch.setattr(AsyncMLCloudClient, "__init__", init)
    database = str(tmp_path / "runs.sqlite")
    args = ["evaluate", "--database", database, "--output-dir", str(tmp_path / "exports")]
    for id_ in IDS:
        args += ["--case-id", id_]
    assert main(args) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["comparison"] is None
    assert main(args) == 0
    second = json.loads(capsys.readouterr().out)
    assert second["comparison"]["baseline_run_id"] == first["run_id"]
    assert second["comparison"]["severity"] == "ok"
    monkeypatch.delenv("MLCLOUD_API_KEY")
    assert main(["compare", first["run_id"], second["run_id"], "--database", database]) == 0
    assert json.loads(capsys.readouterr().out)["pass_rate_delta"] == 0
    assert main(["history", "--database", database]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 2


def test_cli_config_error_no_requests(tmp_path, capsys):
    config = tmp_path / "bad.json"
    config.write_text('{"concurrency":0}')
    assert main(["evaluate", "--config", str(config)]) == 1
    assert "evaluation config" in capsys.readouterr().err


def test_judge_json_schema_matches_verdict(settings, prompt, dataset):
    seen = []
    handler = successful_handler(dataset)

    def handle(request):
        body = json.loads(request.content)
        content = json.loads(body["messages"][-1]["content"])
        if "candidate_summary" in content:
            schema = body["response_format"]["json_schema"]["schema"]
            assert set(schema["properties"]) == {"score", "reason"}
            assert "category" not in schema["properties"]
            seen.append(schema)
        return handler(request)

    judge = replace(load_prompt(JUDGE), generation=GenerationConfig(response_format="json_schema"))

    async def execute():
        async with AsyncMLCloudClient(settings, transport=httpx.MockTransport(handle)) as client:
            return await evaluate(
                prompt, dataset, client=client, judge_prompt=judge, case_ids=IDS[:1]
            )

    assert asyncio.run(execute()).metrics["passed"] == 1
    assert len(seen) == 1


def test_request_error_records_elapsed_and_continues(settings, prompt, dataset):
    def handle(request):
        raise httpx.ConnectError("private request details", request=request)

    run = run_eval(settings, prompt, dataset, handle, case_ids=IDS)
    assert run.metrics["classifier_errors"] == 4
    assert "private request details" not in run.model_dump_json()


@pytest.mark.parametrize("body", [[1, 2], {"choices": []}, {"choices": "broken"}])
def test_invalid_envelope_is_observable(settings, prompt, dataset, body):
    run = run_eval(
        settings, prompt, dataset, lambda r: httpx.Response(200, json=body), case_ids=IDS[:1]
    )
    assert run.metrics["classifier_errors"] == 1


def test_case_progress_and_custom_summary_cutoff(settings, prompt, dataset):
    seen = []
    handler = successful_handler(dataset)

    def handle(request):
        content = json.loads(json.loads(request.content)["messages"][-1]["content"])
        if "candidate_summary" in content:
            return httpx.Response(200, json=envelope('{"score":3,"reason":"Some omissions."}'))
        return handler(request)

    run = run_eval(
        settings,
        prompt,
        dataset,
        handle,
        case_ids=IDS,
        config=EvalConfig(summary_pass_score=3),
        on_progress=lambda done, total: seen.append((done, total)),
    )
    assert run.metrics["passed"] == 4
    assert seen == [(1, 4), (2, 4), (3, 4), (4, 4)]


def test_store_rolls_back_duplicate_id_and_removes_new_export(run, tmp_path):
    store = RunStore(tmp_path / "runs.sqlite")
    store.save(run, tmp_path / "first")
    with pytest.raises(EvaluationError):
        store.save(run, tmp_path / "second")
    assert not (tmp_path / "second" / f"{run.id}.json").exists()
    assert len(store.history()) == 1


def test_cli_incompatible_baseline_stops_before_inference(run, tmp_path, capsys):
    store = RunStore(tmp_path / "runs.sqlite")
    store.save(run, tmp_path / "exports")
    # Full selection differs from the baseline's four-case subset.
    assert (
        main(["evaluate", "--baseline", run.id, "--database", str(tmp_path / "runs.sqlite")]) == 1
    )
    assert "incompatible" in capsys.readouterr().err


@pytest.mark.parametrize(
    "fail_on,drop,severity,expected",
    [
        ("critical", 0.04, "warning", 0),
        ("warning", 0.04, "warning", 3),
        ("critical", 0.09, "critical", 3),
    ],
)
def test_cli_regression_exit_codes(
    settings, prompt, dataset, tmp_path, monkeypatch, capsys, fail_on, drop, severity, expected
):
    baseline = run_eval(settings, prompt, dataset)
    cases = list(baseline.results)
    for i in range(round(100 * drop)):
        cases[i] = cases[i].model_copy(update={"passed": False})
    current = changed_run(baseline, results=tuple(cases), started_at=baseline.finished_at)
    store = RunStore(tmp_path / "runs.sqlite")
    store.save(baseline, tmp_path / "exports")

    async def fake_evaluate(*args, **kwargs):
        return current

    monkeypatch.setattr("model_regression.eval_cli.evaluate", fake_evaluate)
    assert (
        main(
            [
                "evaluate",
                "--database",
                str(tmp_path / "runs.sqlite"),
                "--output-dir",
                str(tmp_path / "exports"),
                "--fail-on",
                fail_on,
            ]
        )
        == expected
    )
    assert json.loads(capsys.readouterr().out)["comparison"]["severity"] == severity


def test_cli_saves_failed_run_and_exits_one(settings, dataset, tmp_path, monkeypatch, capsys):
    original = AsyncMLCloudClient.__init__

    def init(self, settings, **kwargs):
        original(
            self,
            settings,
            transport=httpx.MockTransport(
                lambda r: httpx.Response(429, text="sensitive upstream message")
            ),
        )

    monkeypatch.setattr(AsyncMLCloudClient, "__init__", init)
    database = tmp_path / "runs.sqlite"
    assert (
        main(
            [
                "evaluate",
                "--database",
                str(database),
                "--output-dir",
                str(tmp_path / "exports"),
                "--case-id",
                IDS[0],
            ]
        )
        == 1
    )
    result = json.loads(capsys.readouterr().out)
    assert result["metrics"]["classifier_errors"] == 1
    assert RunStore(database).get(result["run_id"]).results[0].classifier_error
