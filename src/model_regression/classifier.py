"""Feature messages and output parser shared by classification and regression evaluation."""

import json

from pydantic import ValidationError

from model_regression.client import MLCloudClient
from model_regression.errors import InvalidModelOutputError
from model_regression.models import ClassificationResult, EmailInput, PromptConfig


def _email_message(text: str) -> str:
    # Consistent encoding keeps user email text in a data field, outside system instructions.
    # This boundary helps prompting; it does not guarantee resistance to prompt injection.
    return json.dumps({"email": text}, ensure_ascii=False)


def build_messages(email: EmailInput, prompt: PromptConfig) -> list[dict[str, str]]:
    messages = [{"role": "system", "content": prompt.system_prompt}]
    for example in prompt.few_shot_examples:
        messages.extend(
            [
                {"role": "user", "content": _email_message(example.email)},
                {"role": "assistant", "content": example.output.model_dump_json()},
            ]
        )
    messages.append({"role": "user", "content": _email_message(email.text)})
    return messages


def classify_email(
    email_text: str,
    prompt: PromptConfig,
    *,
    client: MLCloudClient,
) -> ClassificationResult:
    """Classify one email using the supplied prompt and explicitly configured client.

    Returns only validated category + summary. Invalid model output is an observable
    failure, rather than a fabricated `general` result or a repaired response.
    """
    email = EmailInput(text=email_text)
    content = client.complete(build_messages(email, prompt), prompt.generation)
    return parse_classification(content)


def parse_classification(content: str) -> ClassificationResult:
    """Shared output contract for synchronous classification and async evaluation."""
    try:
        return ClassificationResult.model_validate_json(content)
    except ValidationError as exc:
        raise InvalidModelOutputError(
            "Model output must be exactly one JSON object with a valid category and a "
            "nonempty summary of at most 500 characters; no extra fields or Markdown."
        ) from exc
