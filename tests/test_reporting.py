import json
from datetime import UTC, datetime, timedelta
from html.parser import HTMLParser
from pathlib import Path

import httpx
import pytest
from pydantic import TypeAdapter, ValidationError

from model_regression.async_client import Completion, TokenUsage
from model_regression.cli import main
from model_regression.comparison import compare_runs
from model_regression.dataset import dataset_fingerprint, load_dataset
from model_regression.diff_report import render_diff_report, write_diff_report
from model_regression.drift import detect_drift
from model_regression.errors import AlertError, EvaluationError, ReportingError
from model_regression.eval_models import CaseResult, EvalConfig, EvalRun, JudgeVerdict
from model_regression.evaluation import metrics
from model_regression.models import ClassificationResult, PromptConfig
from model_regression.prompts import load_prompt, prompt_fingerprint
from model_regression.report_cli import ReportOptions, emit_report
from model_regression.report_models import ReportConfig
from model_regression.reporting import prepare_report, report_url
from model_regression.run_store import RunStore
from model_regression.slack_alerts import build_slack_payload, send_slack, validate_webhook

WEBHOOK = "https://hooks.slack.com/services/TEST/CHANNEL/secret-test-only"
BASE_URL = "https://reports.example.test/evaluations"


@pytest.fixture
def base_run(prompt):
    dataset = load_dataset("data/datasets/support_emails.v1.0.0.json")
    judge = load_prompt("prompts/judge.v1.0.0.yaml")
    results = tuple(
        CaseResult(
            case=case,
            output=case.expected_output,
            classifier=Completion(
                raw_text=case.expected_output.model_dump_json(),
                latency_seconds=0.1,
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            ),
            classifier_latency_seconds=0.11,
            judge_latency_seconds=0.1,
            verdict=JudgeVerdict(score=5, reason="Correct main request."),
            category_match=True,
            passed=True,
            status="scored",
        )
        for case in dataset.cases
    )
    started = datetime(2026, 12, 25, 10, tzinfo=UTC)
    return EvalRun(
        id="run-0",
        started_at=started,
        finished_at=started + timedelta(seconds=1),
        duration_seconds=1.0,
        prompt_version=prompt.version,
        prompt_sha256=prompt_fingerprint(prompt),
        prompt_snapshot=TypeAdapter(PromptConfig).dump_python(prompt, mode="json"),
        dataset_version=dataset.version,
        dataset_sha256=dataset_fingerprint(dataset),
        synthetic=True,
        fully_human_approved=False,
        case_ids=tuple(c.id for c in dataset.cases),
        model="test-model",
        judge_model="test-judge",
        judge_prompt_sha256=prompt_fingerprint(judge),
        judge_prompt_snapshot=TypeAdapter(PromptConfig).dump_python(judge, mode="json"),
        base_url="https://mlcloud.test/v1",
        verify_tls=True,
        config=EvalConfig(),
        comparison_key="same-scoring-contract",
        results=results,
        metrics=metrics(results),
    )


def make_run(base, index, passed, previous=None):
    results = []
    for i, original in enumerate(base.results):
        if i < passed:
            results.append(original)
        else:
            wrong = "general" if original.case.expected_output.category != "general" else "billing"
            output = ClassificationResult(category=wrong, summary="Wrong main request.")
            results.append(
                original.model_copy(
                    update={
                        "output": output,
                        "classifier": original.classifier.model_copy(
                            update={"raw_text": output.model_dump_json()}
                        ),
                        "verdict": JudgeVerdict(score=3, reason="Important intent omitted."),
                        "category_match": False,
                        "passed": False,
                    }
                )
            )
    started = base.started_at + timedelta(minutes=10 * index)
    run = base.model_copy(
        update={
            "id": f"run-{index}",
            "started_at": started,
            "finished_at": started + timedelta(seconds=1),
            "results": tuple(results),
            "metrics": metrics(tuple(results)),
            "comparison": None,
        }
    )
    return run.model_copy(update={"comparison": compare_runs(run, previous)}) if previous else run


def make_history(base, counts):
    runs = []
    for index, count in enumerate(counts):
        runs.append(make_run(base, index, count, runs[-1] if runs else None))
    return runs


def save_runs(tmp_path, runs):
    store = RunStore(tmp_path / "runs.sqlite")
    for run in runs:
        store.save(run, tmp_path / "runs")
    return store


@pytest.mark.parametrize("count", [0, 1, 6])
def test_drift_waits_for_complete_window(base_run, count):
    runs = make_history(base_run, [70] * count)
    drift = detect_drift(runs, ReportConfig())
    assert drift.state == "insufficient_history"
    assert drift.moving_average is None
    assert drift.available_runs == count


def test_slow_drift_despite_no_single_alert(base_run):
    runs = make_history(base_run, [94, 92, 90, 88, 86, 84, 82])
    assert all(not r.comparison or r.comparison["severity"] == "ok" for r in runs)
    drift = detect_drift(runs, ReportConfig())
    assert drift.state == "slow_drift"
    assert drift.moving_average == pytest.approx(0.88)
    assert drift.below_threshold and not drift.individual_alert_run_ids
    assert drift.run_ids == tuple(r.id for r in runs)


def test_exact_threshold_is_healthy_and_window_rolls(base_run):
    runs = make_history(base_run, [0, 90, 90, 90, 90, 90, 90, 90])
    drift = detect_drift(runs, ReportConfig())
    assert drift.moving_average == 0.9
    assert drift.state == "healthy"
    assert runs[0].id not in drift.run_ids


def test_drift_window_and_threshold_are_configurable(base_run):
    runs = make_history(base_run, [85, 84, 83])
    drift = detect_drift(runs, ReportConfig(drift_window=3, drift_threshold=0.85))
    assert drift.state == "slow_drift" and drift.window == 3
    assert drift.moving_average == pytest.approx(0.84)


def test_individual_alert_already_covers_low_mean(base_run):
    runs = make_history(base_run, [99, 85, 84, 83, 82, 81, 80])
    drift = detect_drift(runs, ReportConfig())
    assert drift.state == "covered_by_alert"
    assert drift.individual_alert_run_ids == (runs[1].id,)


def test_execution_errors_do_not_become_slow_quality_drift(base_run):
    runs = make_history(base_run, [85] * 7)
    cases = list(runs[2].results)
    cases[-1] = cases[-1].model_copy(update={"status": "judge_error", "judge_error": "Timed out."})
    runs[2] = runs[2].model_copy(update={"results": tuple(cases)})
    drift = detect_drift(runs, ReportConfig())
    assert drift.state == "data_errors"
    assert drift.error_run_ids == (runs[2].id,)


@pytest.mark.parametrize("problem", ["duplicate", "order", "incompatible"])
def test_drift_rejects_bad_history(base_run, problem):
    runs = make_history(base_run, [95, 94])
    if problem == "duplicate":
        runs.append(runs[1])
    elif problem == "order":
        runs.reverse()
    else:
        runs[0] = runs[0].model_copy(update={"comparison_key": "different"})
    with pytest.raises(EvaluationError):
        detect_drift(runs, ReportConfig())


@pytest.mark.parametrize(
    "values",
    [
        {"drift_window": 1},
        {"trend_runs": 0},
        {"drift_threshold": 1.1},
        {"drift_threshold": float("nan")},
        {"unknown": True},
    ],
)
def test_reporting_config_is_validated(values):
    with pytest.raises(ValidationError):
        ReportConfig(**values)


def test_history_excludes_future_other_datasets_and_duplicate_current(base_run, tmp_path):
    runs = make_history(base_run, [96, 95, 94, 93])
    incompatible = make_run(base_run, 20, 20).model_copy(update={"comparison_key": "different"})
    store = save_runs(tmp_path, [*runs, incompatible])
    history = store.compatible_history(runs[2], 10)
    assert [r.id for r in history] == [r.id for r in runs[:3]]
    assert [r.id for r in store.compatible_history(runs[2], 2)] == [runs[1].id, runs[2].id]


def test_diff_report_scorecards_regressions_and_no_external_assets(base_run, tmp_path):
    baseline, run = make_history(base_run, [100, 91])
    store = save_runs(tmp_path, [baseline, run])
    context = prepare_report(run, store, ReportConfig(), base_url=BASE_URL)
    rendered = render_diff_report(context)
    assert context.status == "fail"
    assert "91.0%" in rendered and "100.0%" in rendered
    assert "-9.0 pp" in rendered and "Regressed cases · 9" in rendered
    assert "Baseline output" in rendered and "Current output" in rendered
    assert baseline.results[-1].output.summary in rendered
    assert "Wrong main request." in rendered
    assert "<svg" in rendered and "<polyline" in rendered
    assert "<script" not in rendered and "<iframe" not in rendered
    assert 'src="http' not in rendered and 'href="http' not in rendered
    assert context.report_url == f"{BASE_URL}/{run.id}.html"
    output = write_diff_report(context, tmp_path / "reports")
    assert output.read_text() == rendered
    manifest = json.loads(output.with_suffix(".report.json").read_text())
    assert manifest["status"] == "fail"
    assert manifest["baseline_run_id"] == baseline.id


class TagCollector(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = []

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))


def test_every_untrusted_text_boundary_is_escaped(base_run, tmp_path):
    bad = '<script>alert("XSS")</script><img src=x onerror=alert(1)>'
    baseline, run = make_history(base_run, [100, 99])
    case = run.results[-1]
    infected = case.model_copy(
        update={
            "case": case.case.model_copy(update={"input": bad, "notes": bad}),
            "output": ClassificationResult(category="billing", summary=bad),
            "classifier": case.classifier.model_copy(update={"raw_text": bad}),
            "verdict": JudgeVerdict(score=2, reason=bad),
            "judge_error": bad,
        }
    )
    run = run.model_copy(update={"model": bad, "results": (*run.results[:-1], infected)})
    store = save_runs(tmp_path, [baseline, run])
    rendered = render_diff_report(prepare_report(run, store, ReportConfig()))
    parser = TagCollector()
    parser.feed(rendered)
    assert not any(tag in {"script", "img", "iframe"} for tag, _ in parser.tags)
    assert "&lt;script&gt;" in rendered
    assert bad not in rendered


def test_first_run_and_single_point_chart(base_run, tmp_path):
    store = save_runs(tmp_path, [base_run])
    context = prepare_report(base_run, store, ReportConfig())
    rendered = render_diff_report(context)
    assert "First compatible run" in rendered
    assert "No pass-to-fail regressions." in rendered
    assert "<circle" in rendered and "<svg" in rendered
    assert context.drift.state == "insufficient_history"
    assert context.status == "pass"


def test_history_fetches_warmup_for_first_visible_moving_mean(base_run, tmp_path):
    runs = make_history(base_run, [95] * 12)
    store = save_runs(tmp_path, runs)
    context = prepare_report(runs[-1], store, ReportConfig(trend_runs=3))
    assert len(context.history) == 9  # 3 visible + 6 warmup
    rendered = render_diff_report(context)
    assert rendered.count("7-run moving average: 95.0%") == 3


def test_report_filename_cannot_escape_directory(base_run, tmp_path):
    store = save_runs(tmp_path, [base_run])
    context = prepare_report(base_run, store, ReportConfig())
    from dataclasses import replace

    context = replace(context, run=base_run.model_copy(update={"id": "../../escape"}))
    with pytest.raises(ReportingError):
        write_diff_report(context, tmp_path / "reports")


@pytest.mark.parametrize(
    "url",
    [
        "https://user:password@reports.test",
        "javascript:alert(1)",
        "https://reports.test?q=secret",
        "https://reports.test/#fragment",
        "http://public.test/reports",
    ],
)
def test_report_url_validation(url):
    with pytest.raises(ReportingError):
        report_url(url, "run-1")


def test_report_url_supports_local_preview_and_encodes_slack_delimiters():
    assert report_url("http://localhost:8000", "run-1") == "http://localhost:8000/run-1.html"
    url = report_url("https://reports.test/a|b<test>", "run-1")
    assert "|" not in url and "<" not in url


def test_slack_payload_includes_status_numbers_and_html_link_only(base_run, tmp_path):
    baseline, run = make_history(base_run, [94, 89])
    store = save_runs(tmp_path, [baseline, run])
    context = prepare_report(run, store, ReportConfig(), base_url=BASE_URL)
    payload = build_slack_payload(context)
    assert "WARN" in payload["text"]
    assert "5 regressions" in payload["text"]
    assert "94.0% → 89.0%" in payload["text"]
    assert payload["blocks"][-1]["elements"][0]["url"] == f"{BASE_URL}/{run.id}.html"
    assert run.results[0].case.input not in json.dumps(payload)
    assert WEBHOOK not in json.dumps(payload)
    assert payload["unfurl_links"] is False


def test_slow_drift_promotes_status_to_warn_and_slack_headline(base_run, tmp_path):
    runs = make_history(base_run, [94, 92, 90, 88, 86, 84, 82])
    store = save_runs(tmp_path, runs)
    context = prepare_report(runs[-1], store, ReportConfig(), base_url=BASE_URL)
    assert context.run.comparison["severity"] == "ok"
    assert context.status == "warn"
    assert "Slow drift" in build_slack_payload(context)["text"]
    assert "88.0%" in build_slack_payload(context)["text"]


@pytest.mark.parametrize(
    "url",
    [
        None,
        "https://evil.test/services/A/B/C",
        WEBHOOK + "?secret=value",
        WEBHOOK.replace("https:", "http:"),
    ],
)
def test_webhook_validation_does_not_echo_secrets(url):
    with pytest.raises(AlertError) as exc:
        validate_webhook(url)
    assert "secret-test-only" not in str(exc.value)


def test_slack_http_post_and_tls_verification():
    seen = []

    def handle(request):
        seen.append(request)
        assert request.method == "POST" and request.url == WEBHOOK
        assert json.loads(request.content) == {"text": "test"}
        return httpx.Response(200, text="ok")

    send_slack(validate_webhook(WEBHOOK), {"text": "test"}, transport=httpx.MockTransport(handle))
    assert len(seen) == 1


@pytest.mark.parametrize(
    "status,body", [(403, WEBHOOK), (429, WEBHOOK), (500, WEBHOOK), (302, WEBHOOK), (200, "not-ok")]
)
def test_slack_failures_no_body_or_secret_and_no_automatic_retry(status, body):
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(status, text=body, headers={"Location": "https://evil.test"})

    with pytest.raises(AlertError) as exc:
        send_slack(validate_webhook(WEBHOOK), {}, transport=httpx.MockTransport(handle))
    assert len(calls) == 1
    assert "secret-test-only" not in str(exc.value)


def test_slack_timeout_delivery_is_explicitly_uncertain():
    def handle(request):
        raise httpx.ReadTimeout(WEBHOOK, request=request)

    with pytest.raises(AlertError, match="uncertain") as exc:
        send_slack(validate_webhook(WEBHOOK), {}, transport=httpx.MockTransport(handle))
    assert "secret-test-only" not in str(exc.value)


def test_slack_success_deduplicated_and_failure_not_marked_sent(base_run, tmp_path, monkeypatch):
    store = save_runs(tmp_path, [base_run])
    calls = []
    monkeypatch.setattr("model_regression.report_cli.send_slack", lambda *a: calls.append(a))
    options = ReportOptions(
        ReportConfig(),
        tmp_path / "reports",
        BASE_URL,
        slack=True,
        webhook=validate_webhook(WEBHOOK),
    )
    assert emit_report(base_run, store, options)["notification_status"] == "sent"
    assert emit_report(base_run, store, options)["notification_status"] == "already_sent"
    assert len(calls) == 1
    assert "secret-test-only" not in repr(options)
    assert b"secret-test-only" not in (tmp_path / "runs.sqlite").read_bytes()


def test_slack_failure_preserves_html_and_run(base_run, tmp_path, monkeypatch):
    store = save_runs(tmp_path, [base_run])

    def fail(*args):
        raise AlertError("Slack unavailable.")

    monkeypatch.setattr("model_regression.report_cli.send_slack", fail)
    options = ReportOptions(
        ReportConfig(),
        tmp_path / "reports",
        BASE_URL,
        slack=True,
        webhook=validate_webhook(WEBHOOK),
    )
    result = emit_report(base_run, store, options)
    assert result["notification_status"] == "error"
    assert Path(result["html_report"]).exists()
    assert store.get(base_run.id) == base_run
    with store._connect() as db:
        assert db.execute("SELECT COUNT(*) FROM slack_deliveries").fetchone()[0] == 0


def test_report_cli_offline_and_dry_run_needs_no_ml_or_slack_key(
    base_run, tmp_path, monkeypatch, capsys
):
    save_runs(tmp_path, [base_run])
    monkeypatch.delenv("MLCLOUD_API_KEY")
    assert (
        main(
            [
                "report",
                base_run.id,
                "--database",
                str(tmp_path / "runs.sqlite"),
                "--report-dir",
                str(tmp_path / "html"),
                "--slack-dry-run",
                "--report-base-url",
                "http://localhost:8000",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["notification_status"] == "dry_run"
    assert result["slack_payload"]["blocks"]
    assert Path(result["html_report"]).exists()


def test_missing_slack_configuration_fails_before_inference(capsys, monkeypatch):
    assert main(["evaluate", "--slack"]) == 1
    assert "REPORT_BASE_URL" in capsys.readouterr().err
    monkeypatch.setenv("REPORT_BASE_URL", BASE_URL)
    assert main(["evaluate", "--slack"]) == 1
    assert "SLACK_WEBHOOK_URL" in capsys.readouterr().err


@pytest.mark.parametrize("fail_on,expected", [("warning", 3), ("critical", 0)])
def test_evaluate_auto_html_and_slow_drift_ci_gate(
    base_run, tmp_path, monkeypatch, capsys, fail_on, expected
):
    runs = make_history(base_run, [94, 92, 90, 88, 86, 84, 82])
    save_runs(tmp_path, runs[:-1])

    async def evaluate(*args, **kwargs):
        return runs[-1]

    monkeypatch.setattr("model_regression.eval_cli.evaluate", evaluate)
    assert (
        main(
            [
                "evaluate",
                "--database",
                str(tmp_path / "runs.sqlite"),
                "--output-dir",
                str(tmp_path / "runs"),
                "--fail-on",
                fail_on,
            ]
        )
        == expected
    )
    result = json.loads(capsys.readouterr().out)
    assert result["drift"]["state"] == "slow_drift"
    assert result["report_status"] == "warn"
    assert Path(result["html_report"]).exists()


def test_cli_slack_delivery_failure_returns_one_after_saving_report(
    base_run, tmp_path, monkeypatch, capsys
):
    save_runs(tmp_path, [base_run])
    monkeypatch.setenv("SLACK_WEBHOOK_URL", WEBHOOK)
    monkeypatch.setenv("REPORT_BASE_URL", BASE_URL)

    def fail(*args):
        raise AlertError("Slack unavailable.")

    monkeypatch.setattr("model_regression.report_cli.send_slack", fail)
    assert (
        main(
            [
                "report",
                base_run.id,
                "--database",
                str(tmp_path / "runs.sqlite"),
                "--report-dir",
                str(tmp_path / "html"),
                "--slack",
            ]
        )
        == 1
    )
    result = json.loads(capsys.readouterr().out)
    assert result["notification_status"] == "error"
    assert Path(result["html_report"]).exists()


def test_slack_always_verifies_tls_and_never_follows_redirects(monkeypatch):
    original = httpx.Client
    seen = []

    def client(**kwargs):
        seen.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr("model_regression.slack_alerts.httpx.Client", client)
    send_slack(
        validate_webhook(WEBHOOK),
        {},
        transport=httpx.MockTransport(lambda request: httpx.Response(200, text="ok")),
    )
    assert seen[0]["verify"] is True
    assert seen[0]["follow_redirects"] is False


def test_slack_fail_status_for_execution_errors_and_raw_invalid_output(base_run, tmp_path):
    baseline, run = make_history(base_run, [100, 99])
    cases = list(run.results)
    cases[-1] = cases[-1].model_copy(
        update={
            "output": None,
            "verdict": None,
            "status": "classifier_error",
            "classifier_error": "Output was truncated.",
            "classifier": cases[-1].classifier.model_copy(
                update={"raw_text": '{"category": "billing"'}
            ),
        }
    )
    run = run.model_copy(update={"results": tuple(cases)})
    store = save_runs(tmp_path, [baseline, run])
    context = prepare_report(run, store, ReportConfig(), base_url=BASE_URL)
    assert context.status == "fail"
    payload = build_slack_payload(context)
    assert "FAIL" in payload["text"]
    assert "Errors: 1" in json.dumps(payload)
    rendered = render_diff_report(context)
    assert "Output was truncated." in rendered
    assert "No valid output" in rendered
    assert "&quot;category&quot;" in rendered


def test_report_config_error_and_unknown_run_are_clear(tmp_path, capsys):
    config = tmp_path / "invalid.json"
    config.write_text('{"drift_window":1}')
    assert (
        main(
            [
                "report",
                "missing",
                "--report-config",
                str(config),
                "--database",
                str(tmp_path / "runs.sqlite"),
            ]
        )
        == 1
    )
    assert "reporting config" in capsys.readouterr().err
    assert main(["report", "missing", "--database", str(tmp_path / "runs.sqlite")]) == 1
    assert "not found" in capsys.readouterr().err


def test_dry_run_never_creates_delivery_record(base_run, tmp_path):
    store = save_runs(tmp_path, [base_run])
    options = ReportOptions(ReportConfig(), tmp_path / "reports", BASE_URL, dry_run=True)
    result = emit_report(base_run, store, options)
    assert result["notification_status"] == "dry_run"
    with store._connect() as db:
        assert db.execute("SELECT COUNT(*) FROM slack_deliveries").fetchone()[0] == 0


def test_report_selects_explicit_compatible_baseline(base_run, tmp_path):
    runs = make_history(base_run, [100, 95, 94])
    store = save_runs(tmp_path, runs)
    context = prepare_report(runs[-1], store, ReportConfig(), baseline_id=runs[0].id)
    assert context.baseline.id == runs[0].id
    assert context.run.comparison["pass_rate_delta_percentage_points"] == pytest.approx(-6)
    assert context.status == "warn"
    assert store.get(runs[-1].id).comparison["baseline_run_id"] == runs[1].id
