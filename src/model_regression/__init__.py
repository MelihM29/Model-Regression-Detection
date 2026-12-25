"""Versioned LLM classification and evaluation datasets."""

from model_regression.async_client import AsyncMLCloudClient
from model_regression.classifier import classify_email
from model_regression.client import MLCloudClient
from model_regression.comparison import compare_runs
from model_regression.dataset import EmailDataset, dataset_fingerprint, load_dataset
from model_regression.eval_models import EvalConfig, EvalRun
from model_regression.evaluation import evaluate
from model_regression.models import ClassificationResult, EmailInput, PromptConfig
from model_regression.prompts import load_prompt, prompt_fingerprint
from model_regression.settings import MLCloudSettings

__all__ = [
    "AsyncMLCloudClient",
    "EvalConfig",
    "EvalRun",
    "compare_runs",
    "evaluate",
    "ClassificationResult",
    "EmailInput",
    "EmailDataset",
    "MLCloudClient",
    "MLCloudSettings",
    "PromptConfig",
    "classify_email",
    "dataset_fingerprint",
    "load_dataset",
    "load_prompt",
    "prompt_fingerprint",
]
