from pathlib import Path

import httpx
import pytest
from dotenv import load_dotenv

from model_regression import MLCloudSettings, load_prompt
from model_regression.configuration import EVAL_ENV, REPORT_ENV

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch):
    # Never use the developer's real credentials or endpoint in offline tests.
    monkeypatch.setenv("MLCLOUD_API_KEY", "test-secret-never-print")
    monkeypatch.setenv("MLCLOUD_MODEL", "test-model")
    monkeypatch.setenv("MLCLOUD_BASE_URL", "https://mlcloud.test/v1")
    monkeypatch.setenv("MLCLOUD_TIMEOUT_SECONDS", "2")
    monkeypatch.delenv("SLACK_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("REPORT_BASE_URL", raising=False)
    for name in (*EVAL_ENV, *REPORT_ENV, "EVAL_CONFIG_PATH", "REPORT_CONFIG_PATH"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(PROJECT_ROOT)

    def isolated_dotenv(dotenv_path=None, *args, **kwargs):
        # A now-populated project .env must never supply real credentials to tests.
        if dotenv_path is None or Path(dotenv_path).resolve() == PROJECT_ROOT / ".env":
            return False
        return load_dotenv(dotenv_path, *args, **kwargs)

    def forbid_network(self, request):
        pytest.fail("Offline tests must use an explicit mock transport; real HTTP is blocked")

    async def forbid_async_network(self, request):
        pytest.fail("Offline tests must mock async HTTP; real HTTP is blocked")

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", forbid_async_network)
    monkeypatch.setattr("model_regression.cli.load_dotenv", isolated_dotenv)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", forbid_network)


@pytest.fixture
def settings():
    return MLCloudSettings.from_env()


@pytest.fixture
def prompt():
    return load_prompt(PROJECT_ROOT / "prompts/v1.0.0.yaml")
