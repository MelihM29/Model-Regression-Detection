"""Prepare immutable reporting views over existing evaluation records."""

import json
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit

from pydantic import AnyHttpUrl, TypeAdapter, ValidationError

from model_regression.comparison import compare_runs
from model_regression.configuration import load_reporting_config
from model_regression.drift import detect_drift
from model_regression.errors import ReportingError
from model_regression.eval_models import EvalRun
from model_regression.report_models import DriftResult, ReportConfig
from model_regression.run_store import RunStore


@dataclass(frozen=True)
class ReportContext:
    run: EvalRun
    baseline: EvalRun | None
    history: list[EvalRun]
    config: ReportConfig
    drift: DriftResult
    status: str
    report_url: str | None


def report_url(base: str | None, run_id: str) -> str | None:
    if not base:
        return None
    try:
        validated = TypeAdapter(AnyHttpUrl).validate_python(base.strip())
    except ValidationError as exc:
        raise ReportingError("REPORT_BASE_URL must be an HTTP(S) URL.") from exc
    parts = urlsplit(str(validated))
    if parts.username or parts.password or parts.query or parts.fragment:
        raise ReportingError("REPORT_BASE_URL cannot contain credentials, query, or fragment.")
    if parts.scheme != "https" and parts.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ReportingError("Use HTTPS for hosted reports, or HTTP on localhost for development.")
    # Quote reserved characters; the link goes in both HTML attributes and Slack JSON.
    path = quote(parts.path.rstrip("/") + "/" + run_id + ".html", safe="/%-._~")
    return urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def load_report_config(path: str | Path | None = None) -> ReportConfig:
    return load_reporting_config(path)


def prepare_report(
    run: EvalRun,
    store: RunStore,
    config: ReportConfig,
    *,
    baseline_id: str | None = None,
    base_url: str | None = None,
) -> ReportContext:
    selected_baseline = baseline_id
    if selected_baseline is None and run.comparison:
        selected_baseline = run.comparison["baseline_run_id"]
    baseline = store.get(selected_baseline) if selected_baseline else store.previous(run)
    comparison = compare_runs(run, baseline) if baseline else None
    current = run.model_copy(update={"comparison": comparison})
    history = store.compatible_history(current, config.trend_runs + config.drift_window - 1)
    drift = detect_drift(history, config)
    has_errors = any(r.status != "scored" for r in run.results)
    severity = comparison["severity"] if comparison else "ok"
    status = (
        "fail"
        if has_errors or severity == "critical"
        else ("warn" if severity == "warning" or drift.state == "slow_drift" else "pass")
    )
    return ReportContext(
        current, baseline, history, config, drift, status, report_url(base_url, current.id)
    )


def report_manifest(context: ReportContext) -> dict:
    return {
        "schema_version": "1.0",
        "run_id": context.run.id,
        "baseline_run_id": context.baseline.id if context.baseline else None,
        "status": context.status,
        "report_url": context.report_url,
        "config": context.config.model_dump(),
        "drift": context.drift.model_dump(mode="json"),
        "trend_run_ids": [r.id for r in context.history[-context.config.trend_runs :]],
        "comparison": context.run.comparison,
    }


def write_manifest(context: ReportContext, path: Path) -> None:
    try:
        path.write_text(json.dumps(report_manifest(context), indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        raise ReportingError("Cannot write reporting metadata.") from exc
