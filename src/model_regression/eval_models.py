"""Versioned evaluation contracts; metrics use fractions, deltas use percentage points."""

from typing import Any, Literal

from pydantic import AwareDatetime, Field, model_validator

from model_regression.async_client import Completion
from model_regression.dataset import DatasetCase
from model_regression.models import ClassificationResult, ContractModel, NonEmptyText

ENGINE_VERSION = "phase3-v1"


class EvalConfig(ContractModel):
    concurrency: int = Field(default=3, ge=1, le=32)
    request_deadline_seconds: float = Field(default=150.0, gt=0, le=600, allow_inf_nan=False)
    summary_pass_score: int = Field(default=4, ge=1, le=5)
    warning_delta: float = Field(default=0.03, ge=0, le=1, allow_inf_nan=False)
    critical_delta: float = Field(default=0.08, ge=0, le=1, allow_inf_nan=False)

    @model_validator(mode="after")
    def ordered_thresholds(self) -> "EvalConfig":
        if self.warning_delta >= self.critical_delta:
            raise ValueError("warning_delta must be smaller than critical_delta")
        return self


class JudgeVerdict(ContractModel):
    score: int = Field(ge=1, le=5)
    reason: NonEmptyText = Field(max_length=1000)


class CaseResult(ContractModel):
    case: DatasetCase
    output: ClassificationResult | None = None
    classifier: Completion | None = None
    classifier_latency_seconds: float = Field(ge=0)
    classifier_error: str | None = None
    judge: Completion | None = None
    judge_latency_seconds: float | None = Field(default=None, ge=0)
    judge_error: str | None = None
    verdict: JudgeVerdict | None = None
    category_match: bool
    passed: bool
    status: Literal["scored", "classifier_error", "judge_error"]


class EvalRun(ContractModel):
    schema_version: Literal["1.0"] = "1.0"
    engine_version: str = ENGINE_VERSION
    id: str
    started_at: AwareDatetime
    finished_at: AwareDatetime
    duration_seconds: float = Field(ge=0)
    prompt_version: str
    prompt_sha256: str
    prompt_snapshot: dict[str, Any]
    dataset_version: str
    dataset_sha256: str
    synthetic: bool
    fully_human_approved: bool
    case_ids: tuple[str, ...]
    model: str
    judge_model: str
    judge_prompt_sha256: str
    judge_prompt_snapshot: dict[str, Any]
    base_url: str
    verify_tls: bool
    config: EvalConfig
    comparison_key: str
    results: tuple[CaseResult, ...]
    metrics: dict[str, Any]
    comparison: dict[str, Any] | None = None
