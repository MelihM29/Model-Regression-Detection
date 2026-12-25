"""Versioned evaluation data, provenance, review status, and structural validation."""

import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import AwareDatetime, Field, StringConstraints, ValidationError, model_validator

from model_regression.errors import DatasetError
from model_regression.models import (
    Category,
    ClassificationResult,
    ContractModel,
    EmailText,
    NonEmptyText,
)

Version = Annotated[str, StringConstraints(pattern=r"^v\d+\.\d+\.\d+$")]
Difficulty = Literal["easy", "medium", "hard"]


class HumanReview(ContractModel):
    status: Literal["pending", "approved", "rejected"] = "pending"
    reviewer: NonEmptyText | None = None
    reviewed_at: AwareDatetime | None = None

    @model_validator(mode="after")
    def consistent_review(self) -> "HumanReview":
        if self.status == "pending":
            if self.reviewer is not None or self.reviewed_at is not None:
                raise ValueError("A pending case cannot claim a completed human review")
        elif self.reviewer is None or self.reviewed_at is None:
            raise ValueError("A completed review requires a reviewer and timezone-aware timestamp")
        return self


class DatasetCase(ContractModel):
    id: Annotated[str, StringConstraints(pattern=r"^email-\d{4}$")]
    input: EmailText
    expected_output: ClassificationResult
    expected_difficulty: Difficulty
    language: Literal["de", "en", "mixed"]
    tags: tuple[NonEmptyText, ...] = Field(min_length=1)
    notes: NonEmptyText
    human_review: HumanReview = Field(default_factory=HumanReview)


class Provenance(ContractModel):
    origin: Literal["ai_generated_synthetic"]
    generator: NonEmptyText
    description: NonEmptyText
    contains_real_customer_data: Literal[False]


class LabelPolicy(ContractModel):
    version: Literal["support-email-v1"]
    primary_intent: NonEmptyText
    tie_break_order: tuple[Category, ...]
    summary_policy: NonEmptyText

    @model_validator(mode="after")
    def known_precedence(self) -> "LabelPolicy":
        if self.tie_break_order != ("billing", "account", "technical", "general"):
            raise ValueError("Tie-break order must match the project's category policy")
        return self


def normalized_email(text: str) -> str:
    """Detect duplicate inputs despite casing, Unicode, or whitespace differences."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip().casefold()


class EmailDataset(ContractModel):
    schema_version: Literal["1.0"]
    dataset_id: Literal["support-emails"]
    version: Version
    created_at: AwareDatetime
    provenance: Provenance
    label_policy: LabelPolicy
    cases: tuple[DatasetCase, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_cases(self) -> "EmailDataset":
        ids = [case.id for case in self.cases]
        if len(set(ids)) != len(ids):
            raise ValueError("Case IDs must be unique")
        inputs = [normalized_email(case.input) for case in self.cases]
        if len(set(inputs)) != len(inputs):
            raise ValueError("Dataset contains duplicate normalized email inputs")
        return self


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON object key")
        result[key] = value
    return result


def load_dataset(path: str | Path, *, require_reviewed: bool = False) -> EmailDataset:
    try:
        raw = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise DatasetError("Cannot read the dataset; check its path and UTF-8 encoding.") from exc
    try:
        # Check duplicate keys before Pydantic's JSON parser could accept the last value.
        json.loads(raw, object_pairs_hook=_unique_json_object)
    except (ValueError, RecursionError) as exc:
        raise DatasetError("Invalid dataset JSON; object keys must be unique.") from exc
    try:
        dataset = EmailDataset.model_validate_json(raw)
    except ValidationError as exc:
        fields = ", ".join(".".join(map(str, error["loc"])) for error in exc.errors())
        raise DatasetError(f"Invalid dataset. Check fields: {fields or 'root'}.") from exc
    if require_reviewed and any(case.human_review.status != "approved" for case in dataset.cases):
        raise DatasetError(
            "This dataset is not fully human-approved; pending or rejected cases remain."
        )
    return dataset


def dataset_fingerprint(dataset: EmailDataset) -> str:
    canonical = json.dumps(
        dataset.model_dump(mode="json"), sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def dataset_summary(dataset: EmailDataset) -> dict[str, Any]:
    return {
        "dataset_id": dataset.dataset_id,
        "version": dataset.version,
        "sha256": dataset_fingerprint(dataset),
        "total_cases": len(dataset.cases),
        "categories": dict(
            sorted(Counter(c.expected_output.category for c in dataset.cases).items())
        ),
        "difficulty": dict(sorted(Counter(c.expected_difficulty for c in dataset.cases).items())),
        "languages": dict(sorted(Counter(c.language for c in dataset.cases).items())),
        "tags": dict(sorted(Counter(tag for c in dataset.cases for tag in set(c.tags)).items())),
        "human_review": dict(sorted(Counter(c.human_review.status for c in dataset.cases).items())),
        "fully_human_approved": all(c.human_review.status == "approved" for c in dataset.cases),
        "origin": dataset.provenance.origin,
    }
