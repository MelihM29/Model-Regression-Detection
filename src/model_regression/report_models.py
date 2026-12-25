"""Configuration and derived reporting contracts, independent of scoring compatibility."""

from typing import Literal

from pydantic import Field

from model_regression.models import ContractModel


class ReportConfig(ContractModel):
    trend_runs: int = Field(default=20, ge=2, le=500)
    drift_window: int = Field(default=7, ge=2, le=100)
    drift_threshold: float = Field(default=0.90, ge=0, le=1, allow_inf_nan=False)


class DriftResult(ContractModel):
    state: Literal[
        "insufficient_history", "healthy", "slow_drift", "covered_by_alert", "data_errors"
    ]
    window: int
    threshold: float
    available_runs: int
    run_ids: tuple[str, ...]
    moving_average: float | None = None
    below_threshold: bool = False
    individual_alert_run_ids: tuple[str, ...] = ()
    error_run_ids: tuple[str, ...] = ()
