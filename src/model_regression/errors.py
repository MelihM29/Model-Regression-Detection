"""Public errors with messages that do not include emails, keys, or response bodies."""


class ModelRegressionError(Exception):
    """Base class for expected application failures."""


class ConfigurationError(ModelRegressionError):
    """Missing or invalid local configuration."""


class PromptConfigError(ModelRegressionError):
    """A prompt file cannot be loaded or validated."""


class ProviderError(ModelRegressionError):
    """The provider failed or returned an invalid response envelope."""


class InvalidModelOutputError(ModelRegressionError):
    """The model failed to produce the required classification output."""


class DatasetError(ModelRegressionError):
    """A dataset is unreadable, invalid, or not approved for a requested use."""


class EvaluationError(ModelRegressionError):
    """Invalid evaluation configuration, stored run, or baseline comparison."""


class ReportingError(ModelRegressionError):
    """Invalid report settings or failed HTML output."""


class AlertError(ModelRegressionError):
    """Missing Slack configuration or failed delivery; never includes webhook secrets."""
