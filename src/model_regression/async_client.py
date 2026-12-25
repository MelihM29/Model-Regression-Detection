"""Async ML Cloud transport with observable completion metadata and bounded deadlines."""

import asyncio
from time import perf_counter
from typing import Any

import httpx
from pydantic import Field, ValidationError

from model_regression.client import _ChatResponse
from model_regression.errors import ConfigurationError, ProviderError
from model_regression.models import ClassificationResult, ContractModel, GenerationConfig
from model_regression.settings import MLCloudSettings


class TokenUsage(ContractModel):
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)


class Completion(ContractModel):
    # Store model text and selected response metadata, never request headers or credentials.
    raw_text: str | None
    response_id: str | None = None
    reported_model: str | None = None
    finish_reason: str | None = None
    latency_seconds: float = Field(ge=0)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    usage_warning: str | None = None
    error: str | None = None


class AsyncMLCloudClient:
    def __init__(
        self,
        settings: MLCloudSettings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.settings = settings
        self._http = httpx.AsyncClient(
            base_url=str(settings.base_url).rstrip("/") + "/",
            headers={"Authorization": f"Bearer {settings.api_key.get_secret_value()}"},
            timeout=httpx.Timeout(
                settings.timeout_seconds, connect=min(10, settings.timeout_seconds)
            ),
            follow_redirects=False,
            verify=settings.verify_tls,
            transport=transport,
        )

    async def __aenter__(self) -> "AsyncMLCloudClient":
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self._http.aclose()

    async def complete(
        self,
        messages: list[dict[str, str]],
        generation: GenerationConfig,
        *,
        model: str | None = None,
        response_schema: dict[str, Any] | None = None,
        deadline_seconds: float = 150,
    ) -> Completion:
        selected_model = model or self.settings.model
        if selected_model is None:
            raise ConfigurationError("A model ID is required for evaluation.")
        payload: dict[str, Any] = {
            "model": selected_model,
            "messages": messages,
            "temperature": generation.temperature,
            "max_tokens": generation.max_tokens,
            "stream": False,
        }
        if generation.response_format == "json_object":
            payload["response_format"] = {"type": "json_object"}
        elif generation.response_format == "json_schema":
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "summary_judgment" if response_schema else "email_classification",
                    "strict": True,
                    "schema": response_schema or ClassificationResult.model_json_schema(),
                },
            }
        started = perf_counter()
        try:
            # HTTPX timeouts bound inactivity; this separately bounds the whole request.
            async with asyncio.timeout(deadline_seconds):
                response = await self._http.post("chat/completions", json=payload)
        except (httpx.TimeoutException, TimeoutError) as exc:
            raise ProviderError("ML Cloud request timed out.") from exc
        except httpx.RequestError as exc:
            raise ProviderError(
                "Cannot connect to ML Cloud; check network, TLS, and base URL."
            ) from exc
        if not response.is_success:
            raise ProviderError(f"ML Cloud request failed (HTTP {response.status_code}).")
        try:
            raw = response.json()
        except ValueError as exc:
            raise ProviderError("ML Cloud returned a response that is not JSON.") from exc
        elapsed = perf_counter() - started
        if not isinstance(raw, dict):
            raise ProviderError("ML Cloud returned an invalid chat-completion envelope.")
        usage = TokenUsage()
        usage_warning = None
        if isinstance(raw.get("usage"), dict):
            try:
                usage = TokenUsage.model_validate(
                    {k: raw["usage"].get(k) for k in TokenUsage.model_fields}
                )
                if (
                    usage.total_tokens is not None
                    and usage.prompt_tokens is not None
                    and usage.completion_tokens is not None
                    and usage.total_tokens != usage.prompt_tokens + usage.completion_tokens
                ):
                    usage = TokenUsage()
                    usage_warning = "Provider returned inconsistent usage; counts are unknown."
            except ValidationError:
                usage_warning = "Provider returned invalid usage; counts are unknown."
        else:
            usage_warning = "Provider did not report token usage."
        # Preserve text even when the completion envelope or finish reason is invalid.
        first = (raw.get("choices") or [None])[0] if isinstance(raw.get("choices"), list) else None
        message = first.get("message") if isinstance(first, dict) else None
        text = message.get("content") if isinstance(message, dict) else None
        finish = first.get("finish_reason") if isinstance(first, dict) else None
        error = None
        try:
            parsed = _ChatResponse.model_validate(raw)
            choice = parsed.choices[0]
            if choice.finish_reason != "stop":
                error = "The model did not finish normally (truncated, filtered, or tool call)."
            elif choice.message.refusal or choice.message.tool_calls:
                error = "The model returned a refusal or tool call."
            elif not choice.message.content or not choice.message.content.strip():
                error = "The model returned no content."
        except ValidationError:
            error = "The model returned an invalid chat-completion envelope."
        return Completion(
            raw_text=text if isinstance(text, str) else None,
            response_id=raw.get("id") if isinstance(raw.get("id"), str) else None,
            reported_model=raw.get("model") if isinstance(raw.get("model"), str) else None,
            finish_reason=finish if isinstance(finish, str) else None,
            latency_seconds=elapsed,
            usage=usage,
            usage_warning=usage_warning,
            error=error,
        )
