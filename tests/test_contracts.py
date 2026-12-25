from dataclasses import FrozenInstanceError, is_dataclass

import pytest
from pydantic import ValidationError

from model_regression.models import ClassificationResult, EmailInput


@pytest.mark.parametrize("category", ["billing", "technical", "account", "general"])
def test_each_supported_category_is_valid(category):
    result = ClassificationResult(category=category, summary="The customer requests help.")
    assert result.model_dump() == {
        "category": category,
        "summary": "The customer requests help.",
    }


@pytest.mark.parametrize(
    "values",
    [
        {"category": "other", "summary": "A request."},
        {"category": "Billing", "summary": "A request."},
        {"category": "general", "summary": " "},
        {"category": "general", "summary": 123},
        {"category": "general", "summary": None},
        {"category": "general", "summary": "x" * 501},
        {"category": "general"},
        {"category": "general", "summary": "A request.", "confidence": 0.9},
    ],
)
def test_invalid_classification_contract_is_rejected(values):
    with pytest.raises(ValidationError):
        ClassificationResult.model_validate(values)


@pytest.mark.parametrize("text", ["", "  \n ", "x" * 50_001, 123, None])
def test_invalid_email_input_is_rejected(text):
    with pytest.raises(ValidationError):
        EmailInput(text=text)


def test_prompt_is_a_validated_immutable_dataclass(prompt):
    assert is_dataclass(prompt)
    with pytest.raises(FrozenInstanceError):
        prompt.version = "v9.0.0"


def test_validation_error_does_not_echo_email():
    private_text = "private-customer-data-" * 3000
    with pytest.raises(ValidationError) as error:
        EmailInput(text=private_text)
    assert "private-customer-data" not in str(error.value)
