"""Rolling pass-rate monitoring over a chronologically ordered compatible history."""

from statistics import mean

from model_regression.errors import EvaluationError
from model_regression.eval_models import EvalRun
from model_regression.report_models import DriftResult, ReportConfig


def pass_rate(run: EvalRun) -> float:
    if not run.results:
        raise EvaluationError("Reporting requires nonempty evaluation results.")
    return sum(r.passed for r in run.results) / len(run.results)


def detect_drift(runs: list[EvalRun], config: ReportConfig) -> DriftResult:
    """Use a complete window, including current run; never invent missing observations.

    This is a rolling quality threshold, not an input-distribution drift test.
    Any per-run warning/critical in the window already accounts for the deterioration.
    Request/judge errors in the window prevent claiming a slow quality drift.
    """
    if runs:
        if len({r.id for r in runs}) != len(runs):
            raise EvaluationError("Drift history contains duplicate runs.")
        if any(r.comparison_key != runs[-1].comparison_key for r in runs):
            raise EvaluationError("Drift history contains incompatible evaluation runs.")
        if any(a.finished_at > b.finished_at for a, b in zip(runs, runs[1:], strict=False)):
            raise EvaluationError("Drift history must be in chronological order.")
    window = runs[-config.drift_window :]
    common = {
        "window": config.drift_window,
        "threshold": config.drift_threshold,
        "available_runs": len(window),
        "run_ids": tuple(r.id for r in window),
    }
    if len(window) < config.drift_window:
        return DriftResult(state="insufficient_history", **common)
    average = mean(pass_rate(r) for r in window)
    below = round(average, 12) < config.drift_threshold
    alerts = tuple(
        r.id for r in window if r.comparison and r.comparison["severity"] in {"warning", "critical"}
    )
    errors = tuple(r.id for r in window if any(c.status != "scored" for c in r.results))
    if errors:
        state = "data_errors"
    elif not below:
        state = "healthy"
    elif alerts:
        state = "covered_by_alert"
    else:
        state = "slow_drift"
    return DriftResult(
        state=state,
        moving_average=average,
        below_threshold=below,
        individual_alert_run_ids=alerts,
        error_run_ids=errors,
        **common,
    )
