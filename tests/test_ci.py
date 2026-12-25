import json
import shutil
from pathlib import Path

import httpx
import pytest
import yaml

from model_regression.async_client import AsyncMLCloudClient
from model_regression.ci_runner import changed_files, plan_pairs
from model_regression.cli import main
from model_regression.configuration import load_eval_config, load_reporting_config
from model_regression.dataset import load_dataset
from model_regression.errors import EvaluationError, ReportingError
from model_regression.prompts import prompt_fingerprint


@pytest.fixture
def candidate(tmp_path):
    proposed = tmp_path / "proposed"
    shutil.copytree("prompts", proposed)
    return proposed


def modify(path, *, marker="CI_CANDIDATE", version=None):
    data = yaml.safe_load(path.read_text())
    data["system_prompt"] += "\n" + marker
    if version:
        data["version"] = version
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")


def pairs(candidate):
    return plan_pairs(
        Path("prompts").resolve(),
        candidate,
        baseline_prompt=Path("prompts/v1.0.0.yaml").resolve(),
        judge_prompt=Path("prompts/judge.v1.0.0.yaml").resolve(),
    )


def mock_inference(monkeypatch, *, failures=0, baseline_error=False, candidate_error=False):
    dataset = load_dataset("data/datasets/support_emails.v1.0.0.json")
    lookup = {case.input: (i, case) for i, case in enumerate(dataset.cases)}
    calls = []

    def handle(request):
        data = json.loads(request.content)
        content = json.loads(data["messages"][-1]["content"])
        calls.append(data)
        if "candidate_summary" in content:
            text = '{"score":5,"reason":"Correct summary."}'
        else:
            candidate = "CI_CANDIDATE" in data["messages"][0]["content"]
            if (candidate and candidate_error) or (not candidate and baseline_error):
                return httpx.Response(429, text="test-secret-never-print")
            index, case = lookup[content["email"]]
            output = case.expected_output.model_dump()
            if candidate and index < failures:
                output["category"] = "general" if output["category"] != "general" else "billing"
            text = json.dumps(output)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
            },
        )

    original = AsyncMLCloudClient.__init__

    def init(self, settings, **kwargs):
        original(self, settings, transport=httpx.MockTransport(handle))

    monkeypatch.setattr(AsyncMLCloudClient, "__init__", init)
    return calls


def test_unchanged_prompts_make_no_pairs(candidate):
    assert changed_files(Path("prompts"), candidate) == []
    assert pairs(candidate) == ([], [])


def test_existing_prompt_uses_its_old_revision(candidate):
    modify(candidate / "v1.1.0.yaml")
    plan, _ = pairs(candidate)
    assert len(plan) == 1
    assert plan[0].baseline.version == "v1.1.0"
    assert plan[0].baseline.system_prompt != plan[0].candidate.system_prompt
    assert plan[0].judge.version == "v1.0.0"


def test_new_prompt_uses_active_baseline(candidate):
    target = candidate / "v1.2.0.yaml"
    shutil.copyfile(candidate / "v1.1.0.yaml", target)
    modify(target, version="v1.2.0")
    plan, _ = pairs(candidate)
    assert plan[0].baseline.version == "v1.0.0"
    assert plan[0].candidate.version == "v1.2.0"


def test_judge_revision_holds_proposed_judge_fixed(candidate):
    modify(candidate / "judge.v1.0.0.yaml", marker="JUDGE_REVISION")
    plan, _ = pairs(candidate)
    assert len(plan) == 1
    assert "JUDGE_REVISION" in plan[0].judge.system_prompt
    assert prompt_fingerprint(plan[0].baseline) == prompt_fingerprint(plan[0].candidate)
    assert "not judge calibration" in plan[0].note


def test_deleted_version_cannot_silently_pass(candidate):
    (candidate / "v1.1.0.yaml").unlink()
    with pytest.raises(EvaluationError, match="retained"):
        pairs(candidate)


def test_symlinks_are_rejected_before_loading(candidate, tmp_path):
    (candidate / "alias.yaml").symlink_to(tmp_path / "outside-secret.yaml")
    with pytest.raises(EvaluationError, match="Symlinks"):
        pairs(candidate)


def test_documentation_change_is_not_sent_to_model(candidate):
    (candidate / "README.md").write_text("Prompt notes")
    plan, notes = pairs(candidate)
    assert not plan and "Non-YAML" in notes[0]


@pytest.mark.parametrize(
    "failures,status,code", [(0, "pass", 0), (4, "warn", 0), (8, "warn", 0), (9, "fail", 3)]
)
def test_ci_fresh_baseline_diffs_reports_and_gate(
    candidate, tmp_path, monkeypatch, capsys, failures, status, code
):
    modify(candidate / "v1.0.0.yaml")
    calls = mock_inference(monkeypatch, failures=failures)
    output = tmp_path / "ci"
    assert main(["ci", "--candidate-prompts", str(candidate), "--output-dir", str(output)]) == code
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == status and summary["exit_code"] == code
    item = summary["evaluations"][0]
    assert item["comparison"]["baseline_pass_rate"] == 1
    assert item["comparison"]["current_pass_rate"] == (100 - failures) / 100
    assert len(item["comparison"]["regressions"]) == failures
    assert len(calls) == 400  # 100 classifier + 100 judge requests on EACH side
    assert (output / "reports" / f"{item['run_id']}.html").exists()
    assert (output / "index.html").exists()
    assert json.loads((output / "summary.json").read_text()) == summary
    assert f"**Status: {status.upper()}**" in (output / "summary.md").read_text()
    assert "test-secret-never-print" not in (output / "summary.md").read_text()


def test_shared_baseline_reused_for_multiple_new_prompts(candidate, tmp_path, monkeypatch, capsys):
    for name in ("v1.2.0.yaml", "v1.3.0.yaml"):
        shutil.copyfile(candidate / "v1.0.0.yaml", candidate / name)
        modify(candidate / name, version=name.removesuffix(".yaml"))
    calls = mock_inference(monkeypatch)
    assert (
        main(["ci", "--candidate-prompts", str(candidate), "--output-dir", str(tmp_path / "ci")])
        == 0
    )
    summary = json.loads(capsys.readouterr().out)
    assert len(summary["evaluations"]) == 2
    assert len({r["baseline_run_id"] for r in summary["evaluations"]}) == 1
    assert len(calls) == 600


@pytest.mark.parametrize("baseline_error", [True, False])
def test_request_failures_are_error_not_quality_pass(
    candidate, tmp_path, monkeypatch, capsys, baseline_error
):
    modify(candidate / "v1.0.0.yaml")
    mock_inference(monkeypatch, baseline_error=baseline_error, candidate_error=not baseline_error)
    output = tmp_path / "ci"
    assert main(["ci", "--candidate-prompts", str(candidate), "--output-dir", str(output)]) == 1
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "error"
    assert list((output / "reports").glob("*.html"))
    assert "test-secret-never-print" not in (output / "summary.md").read_text()


def test_invalid_prompt_generates_error_summary_before_any_request(candidate, tmp_path, capsys):
    (candidate / "v1.0.0.yaml").write_text("invalid: prompt")
    output = tmp_path / "ci"
    assert main(["ci", "--candidate-prompts", str(candidate), "--output-dir", str(output)]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "error"
    assert (output / "summary.md").exists()
    assert (output / "index.html").exists()


def test_ci_does_not_send_slack_with_environment_configured(
    candidate, tmp_path, monkeypatch, capsys
):
    modify(candidate / "v1.0.0.yaml")
    mock_inference(monkeypatch)
    monkeypatch.setenv("SLACK_WEBHOOK_URL", "https://hooks.slack.com/services/TEST/TEST/SECRET")
    monkeypatch.setenv("REPORT_BASE_URL", "")

    def forbidden(*args):
        pytest.fail("CI must not post Slack messages")

    monkeypatch.setattr("model_regression.report_cli.send_slack", forbidden)
    assert (
        main(["ci", "--candidate-prompts", str(candidate), "--output-dir", str(tmp_path / "ci")])
        == 0
    )
    assert json.loads(capsys.readouterr().out)["status"] == "pass"


@pytest.mark.parametrize(
    "values,expected",
    [
        ({"EVAL_WARNING_DELTA": "0.01", "EVAL_CRITICAL_DELTA": "0.05"}, (0.01, 0.05)),
        ({"EVAL_WARNING_DELTA": "0", "EVAL_CRITICAL_DELTA": "0.1"}, (0, 0.1)),
    ],
)
def test_container_threshold_env_overrides(monkeypatch, values, expected):
    for key, value in values.items():
        monkeypatch.setenv(key, value)
    config = load_eval_config()
    assert (config.warning_delta, config.critical_delta) == expected


@pytest.mark.parametrize(
    "name,value",
    [
        ("EVAL_WARNING_DELTA", "NaN"),
        ("EVAL_CONCURRENCY", "0"),
        ("EVAL_CRITICAL_DELTA", "bad"),
        ("EVAL_SUMMARY_PASS_SCORE", "6"),
    ],
)
def test_invalid_env_cannot_weaken_gate_silently(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(EvaluationError):
        load_eval_config()


def test_cli_concurrency_overrides_env(monkeypatch):
    monkeypatch.setenv("EVAL_CONCURRENCY", "5")
    assert load_eval_config(concurrency=2).concurrency == 2


def test_config_path_env_and_explicit_path_precedence(monkeypatch, tmp_path):
    config = tmp_path / "evaluation.json"
    config.write_text('{"warning_delta":0.01,"critical_delta":0.02}')
    monkeypatch.setenv("EVAL_CONFIG_PATH", str(config))
    assert load_eval_config().critical_delta == 0.02
    assert load_eval_config("config/evaluation.v1.json").critical_delta == 0.08


def test_report_threshold_env(monkeypatch):
    monkeypatch.setenv("REPORT_DRIFT_WINDOW", "5")
    monkeypatch.setenv("REPORT_DRIFT_THRESHOLD", "0.85")
    assert load_reporting_config().drift_window == 5
    assert load_reporting_config().drift_threshold == 0.85
    monkeypatch.setenv("REPORT_DRIFT_WINDOW", "bad")
    with pytest.raises(ReportingError):
        load_reporting_config()


def test_runtime_lock_matches_installed_tested_lock():
    runtime = {
        line
        for line in Path("requirements.runtime.lock").read_text().splitlines()
        if line and not line.startswith("#")
    }
    complete = set(Path("requirements.lock").read_text().splitlines())
    assert runtime <= complete
    assert not any(line.startswith(("pytest", "ruff")) for line in runtime)


def test_workflow_uses_real_baseline_and_publishes_before_gate():
    workflow = yaml.load(
        Path(".github/workflows/llm-regression.yml").read_text(), Loader=yaml.BaseLoader
    )
    assert "pull_request" in workflow["on"]
    assert "paths" not in workflow["on"]["pull_request"]  # required check on every PR
    assert "pull_request_target" not in workflow["on"]
    steps = workflow["jobs"]["regression"]["steps"]
    names = [s.get("name", "") for s in steps]
    assert names.index("Upload reports and raw results") < names.index("Enforce regression gate")
    assert names.index("Comment on the pull request") < names.index("Enforce regression gate")
    assert any("base.sha" in s.get("with", {}).get("ref", "") for s in steps)
    assert all(len(s["uses"].split("@")[-1]) == 40 for s in steps if "uses" in s)
    assert workflow["jobs"]["regression"]["permissions"]["pull-requests"] == "write"


def test_dependency_free_filter_detects_deletion_and_symlink(candidate, tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("detect_changes", "ci/detect_changes.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert not module.changed(Path("prompts"), candidate)
    (candidate / "v1.0.0.yaml").unlink()
    assert module.changed(Path("prompts"), candidate)
    link = tmp_path / "alias"
    link.symlink_to(candidate, target_is_directory=True)
    assert module.changed(Path("prompts"), link)
