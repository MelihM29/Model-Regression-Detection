"""Shared, runtime-validated contracts for the feature and evaluations."""

from dataclasses import field
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints
from pydantic.dataclasses import dataclass

NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
EmailText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=50_000)
]
SummaryText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
Category = Literal["billing", "technical", "account", "general"]


class ContractModel(BaseModel):
    """Reject unknown fields and coercion; avoid echoing sensitive inputs in errors."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)


class EmailInput(ContractModel):
    """The feature accepts an email body, rather than a syntactically valid address."""

    text: EmailText


class ClassificationResult(ContractModel):
    category: Category
    summary: SummaryText


class FewShotExample(ContractModel):
    email: EmailText
    output: ClassificationResult


class GenerationConfig(ContractModel):
    temperature: float = Field(default=0.0, ge=0.0, le=2.0, allow_inf_nan=False)
    max_tokens: int = Field(default=4096, ge=1, le=32768)
    # Provider capabilities differ: compatibility changes must be explicit and versioned.
    response_format: Literal["json_object", "json_schema", "text"] = "json_object"


@dataclass(frozen=True, config=ConfigDict(extra="forbid", hide_input_in_errors=True))
class PromptConfig:
    """A real dataclass with Pydantic validation, consumed by the eval runner."""

    version: Annotated[str, StringConstraints(pattern=r"^v\d+\.\d+\.\d+$")]
    timestamp: AwareDatetime
    system_prompt: NonEmptyText
    few_shot_examples: tuple[FewShotExample, ...] = ()
    generation: GenerationConfig = field(default_factory=GenerationConfig)
