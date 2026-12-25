"""Explicit ML Cloud configuration; no fallback to another provider."""

import os
from typing import Annotated
from urllib.parse import urlsplit

from pydantic import (
    AnyHttpUrl,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    StringConstraints,
    ValidationError,
    field_validator,
)

from model_regression.errors import ConfigurationError

DEFAULT_BASE_URL = "https://llm.mlcloud.uni-tuebingen.de/v1"


class MLCloudSettings(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, validate_default=True, hide_input_in_errors=True
    )

    api_key: SecretStr = Field(repr=False)
    base_url: AnyHttpUrl = DEFAULT_BASE_URL
    model: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] | None = None
    timeout_seconds: float = Field(default=120.0, gt=0, le=600, allow_inf_nan=False)
    verify_tls: bool = True

    @field_validator("api_key")
    @classmethod
    def nonempty_key(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().strip():
            raise ValueError("An ML Cloud virtual key is required")
        return SecretStr(value.get_secret_value().strip())

    @field_validator("base_url")
    @classmethod
    def safe_base_url(cls, value: AnyHttpUrl) -> AnyHttpUrl:
        parts = urlsplit(str(value))
        if parts.username or parts.password or parts.query or parts.fragment:
            raise ValueError("The base URL must not contain credentials, a query, or a fragment")
        if parts.scheme != "https" and parts.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("Use HTTPS, except for an explicit local development endpoint")
        return value

    @classmethod
    def from_env(cls, *, require_model: bool = True) -> "MLCloudSettings":
        """The CLI loads .env explicitly; library callers control their own environment."""
        if not os.environ.get("MLCLOUD_API_KEY", "").strip():
            raise ConfigurationError("Set MLCLOUD_API_KEY to your university virtual key.")
        model = os.environ.get("MLCLOUD_MODEL", "").strip() or None
        if require_model and model is None:
            raise ConfigurationError(
                "Set MLCLOUD_MODEL to an exact model ID from `model-regression models`."
            )
        try:
            return cls(
                api_key=os.environ["MLCLOUD_API_KEY"],
                base_url=os.environ.get("MLCLOUD_BASE_URL", DEFAULT_BASE_URL),
                model=model,
                timeout_seconds=os.environ.get("MLCLOUD_TIMEOUT_SECONDS", "120"),
            )
        except ValidationError as exc:
            raise ConfigurationError(
                "Invalid ML Cloud configuration; check the base URL, key, model, and timeout."
            ) from exc
