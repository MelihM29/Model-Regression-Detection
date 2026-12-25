"""Small synchronous client for ML Cloud's compatible chat-completions API."""

import ssl
from types import TracebackType
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from model_regression.errors import ConfigurationError, InvalidModelOutputError, ProviderError
from model_regression.models import ClassificationResult, GenerationConfig
from model_regression.settings import MLCloudSettings


class _Message(BaseModel):
    model_config = ConfigDict(strict=True)
    content: str | None = None
    refusal: str | None = None
    tool_calls: list[dict[str, Any]] | None = None


class _Choice(BaseModel):
    message: _Message
    finish_reason: str


class _ChatResponse(BaseModel):
    choices: list[_Choice] = Field(min_length=1, max_length=1)


class _ModelInfo(BaseModel):
    id: str = Field(min_length=1)


class _ModelsResponse(BaseModel):
    data: list[_ModelInfo]


class MLCloudClient:
    """Owns an HTTP connection pool; use as a context manager.

    No automatic content repair, provider fallback, or request retries are performed.
    The evaluation runner uses the companion async client to record feature failures.
    """

    def __init__(
        self,
        settings: MLCloudSettings,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.settings = settings
        self._http = httpx.Client(
            base_url=str(settings.base_url).rstrip("/") + "/",
            headers={
                "Authorization": f"Bearer {settings.api_key.get_secret_value()}",
                "Accept": "application/json",
            },
            timeout=httpx.Timeout(
                settings.timeout_seconds, connect=min(10, settings.timeout_seconds)
            ),
            follow_redirects=False,
            verify=settings.verify_tls,
            transport=transport,
        )

    def __enter__(self) -> "MLCloudClient":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._http.close()

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = self._http.request(method, path, **kwargs)
        except httpx.TimeoutException as exc:
            raise ProviderError(
                "ML Cloud request timed out; no classification was produced."
            ) from exc
        except httpx.RequestError as exc:
            cause: BaseException | None = exc
            while cause is not None:
                if isinstance(cause, ssl.SSLCertVerificationError):
                    raise ProviderError(
                        "ML Cloud TLS certificate verification failed; check the server "
                        "certificate chain and local trust configuration."
                    ) from exc
                cause = cause.__cause__
            raise ProviderError(
                "Cannot connect to ML Cloud; check network access and the base URL."
            ) from exc
        if not response.is_success:
            hints = {
                400: "Check the model ID, token budget, and configured response format.",
                401: "Check your university virtual key.",
                403: "Check your key's access to this model.",
                404: "Check the base URL and exact model ID.",
                429: "The service is rate limited; try again later.",
            }
            hint = hints.get(response.status_code, "The service did not accept the request.")
            raise ProviderError(f"ML Cloud request failed (HTTP {response.status_code}). {hint}")
        try:
            return response.json()
        except ValueError as exc:
            raise ProviderError("ML Cloud returned a response that is not JSON.") from exc

    def list_models(self) -> list[str]:
        """Discover account-visible model IDs without choosing a model implicitly."""
        payload = self._request("GET", "models")
        try:
            result = _ModelsResponse.model_validate(payload)
        except ValidationError as exc:
            raise ProviderError("ML Cloud returned an invalid model-list response.") from exc
        return sorted({model.id for model in result.data})

    def complete(self, messages: list[dict[str, str]], generation: GenerationConfig) -> str:
        if self.settings.model is None:
            raise ConfigurationError("A model ID is required for classification.")
        payload: dict[str, Any] = {
            "model": self.settings.model,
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
                    "name": "email_classification",
                    "strict": True,
                    "schema": ClassificationResult.model_json_schema(),
                },
            }
        raw_response = self._request("POST", "chat/completions", json=payload)
        try:
            response = _ChatResponse.model_validate(raw_response)
        except ValidationError as exc:
            raise ProviderError("ML Cloud returned an invalid chat-completion response.") from exc
        choice = response.choices[0]
        if choice.finish_reason != "stop":
            raise InvalidModelOutputError(
                "The model did not finish normally; output may be truncated, filtered, "
                "or a tool call."
            )
        if choice.message.refusal or choice.message.tool_calls:
            raise InvalidModelOutputError(
                "The model returned a refusal or tool call instead of JSON."
            )
        if not choice.message.content or not choice.message.content.strip():
            raise InvalidModelOutputError("The model returned no classification content.")
        return choice.message.content
