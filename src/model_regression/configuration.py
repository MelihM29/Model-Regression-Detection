"""Config files plus validated environment overrides for CLI, Docker, and CI."""

import os
from pathlib import Path
from typing import TypeVar

from pydantic import ValidationError

from model_regression.errors import EvaluationError, ReportingError
from model_regression.eval_models import EvalConfig
from model_regression.models import ContractModel
from model_regression.report_models import ReportConfig

EVAL_ENV = {
    "EVAL_CONCURRENCY": ("concurrency", int),
    "EVAL_REQUEST_DEADLINE_SECONDS": ("request_deadline_seconds", float),
    "EVAL_SUMMARY_PASS_SCORE": ("summary_pass_score", int),
    "EVAL_WARNING_DELTA": ("warning_delta", float),
    "EVAL_CRITICAL_DELTA": ("critical_delta", float),
}
REPORT_ENV = {
    "REPORT_TREND_RUNS": ("trend_runs", int),
    "REPORT_DRIFT_WINDOW": ("drift_window", int),
    "REPORT_DRIFT_THRESHOLD": ("drift_threshold", float),
}
Config = TypeVar("Config", bound=ContractModel)


def _load(path: Path, contract: type[Config], overrides: dict) -> Config:
    config = contract.model_validate_json(path.read_text(encoding="utf-8"))
    values = config.model_dump()
    for name, (field, convert) in overrides.items():
        if name in os.environ:
            values[field] = convert(os.environ[name])
    return contract.model_validate(values)


def load_eval_config(
    path: str | Path | None = None, *, concurrency: int | None = None
) -> EvalConfig:
    selected = Path(path or os.environ.get("EVAL_CONFIG_PATH", "config/evaluation.v1.json"))
    try:
        config = _load(selected, EvalConfig, EVAL_ENV)
        if concurrency is not None:
            config = EvalConfig.model_validate({**config.model_dump(), "concurrency": concurrency})
        return config
    except (OSError, UnicodeError, ValueError, ValidationError) as exc:
        raise EvaluationError(
            "Cannot load evaluation config; check file and EVAL_* overrides."
        ) from exc


def load_reporting_config(path: str | Path | None = None) -> ReportConfig:
    selected = Path(path or os.environ.get("REPORT_CONFIG_PATH", "config/reporting.v1.json"))
    try:
        return _load(selected, ReportConfig, REPORT_ENV)
    except (OSError, UnicodeError, ValueError, ValidationError) as exc:
        raise ReportingError(
            "Cannot load reporting config; check file and REPORT_* overrides."
        ) from exc
