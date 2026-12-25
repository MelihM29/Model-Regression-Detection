"""Paired regression deltas and exact McNemar test, separate from heuristic gates."""

import math
from typing import Any

from model_regression.errors import EvaluationError
from model_regression.eval_models import EvalConfig, EvalRun


def severity(delta: float, config: EvalConfig) -> str:
    # Strictly EXCEEDS the threshold. Only deterioration triggers a quality warning.
    # Round numerical noise so exactly -3 percentage points is not spuriously flagged.
    drop = round(-delta, 12)
    if drop > config.critical_delta:
        return "critical"
    if drop > config.warning_delta:
        return "warning"
    return "ok"


def exact_mcnemar(regressions: int, improvements: int) -> float:
    """Two-sided exact paired test, null hypothesis: either flip direction equally likely."""
    n = regressions + improvements
    if n == 0:
        return 1.0
    # Integer arithmetic avoids numerical underflow for the small evaluation sets.
    tail = sum(math.comb(n, k) for k in range(min(regressions, improvements) + 1))
    return min(1.0, 2 * tail / (2**n))


def compare_runs(current: EvalRun, baseline: EvalRun) -> dict[str, Any]:
    if current.id == baseline.id:
        raise EvaluationError("Cannot compare an evaluation run with itself.")
    if current.comparison_key != baseline.comparison_key or current.case_ids != baseline.case_ids:
        raise EvaluationError("Runs have incompatible datasets, selections, judges, or pass rules.")
    if len(current.results) != len(current.case_ids) or len(baseline.results) != len(
        baseline.case_ids
    ):
        raise EvaluationError("Run results do not cover the declared case selection.")
    before = {r.case.id: r for r in baseline.results}
    after = {r.case.id: r for r in current.results}
    if set(before) != set(current.case_ids) or set(after) != set(current.case_ids):
        raise EvaluationError("Run results contain inconsistent case IDs.")
    regressions = [id_ for id_ in current.case_ids if before[id_].passed and not after[id_].passed]
    improvements = [id_ for id_ in current.case_ids if not before[id_].passed and after[id_].passed]
    # Compute from stored case outcomes rather than trusting redundant aggregate metrics.
    n = len(current.case_ids)
    previous_rate = sum(r.passed for r in baseline.results) / n
    current_rate = sum(r.passed for r in current.results) / n
    delta = current_rate - previous_rate
    per_category = {}
    for category in ("billing", "account", "technical", "general"):
        ids = [r.case.id for r in current.results if r.case.expected_output.category == category]
        if ids:
            previous = sum(before[id_].category_match for id_ in ids) / len(ids)
            now = sum(after[id_].category_match for id_ in ids) / len(ids)
            per_category[category] = {
                "cases": len(ids),
                "baseline_accuracy": previous,
                "current_accuracy": now,
                "delta": now - previous,
                "delta_percentage_points": 100 * (now - previous),
                "severity": severity(now - previous, current.config),
            }
    affected_by_errors = [
        id_
        for id_ in current.case_ids
        if before[id_].status != "scored" or after[id_].status != "scored"
    ]
    p = exact_mcnemar(len(regressions), len(improvements))
    return {
        "baseline_run_id": baseline.id,
        "current_run_id": current.id,
        "baseline_pass_rate": previous_rate,
        "current_pass_rate": current_rate,
        "pass_rate_delta": delta,
        "pass_rate_delta_percentage_points": 100 * delta,
        "severity": severity(delta, current.config),
        "per_category": per_category,
        "regressions": regressions,
        "improvements": improvements,
        "flipped_cases": len(regressions) + len(improvements),
        "error_affected_case_ids": affected_by_errors,
        "statistical_test": {
            "name": "exact_two_sided_mcnemar",
            "p_value": p,
            "alpha": 0.05,
            "significant_at_0_05": p < 0.05,
            "interpretation": (
                "Paired pass/fail outcomes on this fixed dataset; not evidence of population "
                "accuracy. Request/judge errors and correlated cases can confound the test."
            ),
        },
    }
