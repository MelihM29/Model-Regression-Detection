import io
import json

import httpx
import pytest
from pydantic import ValidationError

from model_regression import MLCloudClient, MLCloudSettings
from model_regression.cli import main
from model_regression.errors import ConfigurationError


def test_settings_hide_api_key(settings):
    assert "test-secret-never-print" not in repr(settings)
    assert "test-secret-never-print" not in settings.model_dump_json()


def test_missing_key_fails_clearly(monkeypatch):
    monkeypatch.delenv("MLCLOUD_API_KEY")
    with pytest.raises(ConfigurationError, match="MLCLOUD_API_KEY"):
        MLCloudSettings.from_env()


def test_missing_model_fails_without_implicit_selection(monkeypatch):
    monkeypatch.delenv("MLCLOUD_MODEL")
    with pytest.raises(ConfigurationError, match="MLCLOUD_MODEL"):
        MLCloudSettings.from_env()
    assert MLCloudSettings.from_env(require_model=False).model is None


def test_provider_default_is_university_not_external_service(monkeypatch):
    monkeypatch.delenv("MLCLOUD_BASE_URL")
    assert str(MLCloudSettings.from_env().base_url) == "https://llm.mlcloud.uni-tuebingen.de/v1"


@pytest.mark.parametrize(
    "url",
    [
        "http://remote.test/v1",
        "https://user:password@remote.test/v1",
        "https://remote.test/v1?api_key=secret",
        "https://remote.test/v1#fragment",
    ],
)
def test_unsafe_base_urls_are_rejected(url):
    with pytest.raises(ValidationError):
        MLCloudSettings(api_key="test-key", base_url=url)


def test_loopback_development_endpoint_is_allowed():
    assert MLCloudSettings(api_key="test-key", base_url="http://localhost:8000/v1")


def test_prompt_validation_cli_works_without_credentials(monkeypatch, capsys):
    monkeypatch.delenv("MLCLOUD_API_KEY")
    assert main(["validate-prompt", "prompts/v1.1.0.yaml"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["version"] == "v1.1.0"
    assert data["few_shot_examples"] == 4
    assert len(data["sha256"]) == 64


@pytest.mark.parametrize("source", ["text", "file", "stdin"])
def test_classification_cli_outputs_only_contract_json(monkeypatch, capsys, tmp_path, source):
    def handle(request):
        assert (
            json.loads(json.loads(request.content)["messages"][-1]["content"])["email"] == "Help."
        )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": (
                                '{"category":"general","summary":"The customer requests help."}'
                            )
                        },
                    }
                ]
            },
        )

    monkeypatch.setattr(
        "model_regression.cli.MLCloudClient",
        lambda settings: MLCloudClient(settings, transport=httpx.MockTransport(handle)),
    )
    if source == "text":
        args = ["--email", "Help."]
    elif source == "stdin":
        monkeypatch.setattr("sys.stdin", io.StringIO("Help."))
        args = ["--email-file", "-"]
    else:
        path = tmp_path / "email.txt"
        path.write_text("Help.", encoding="utf-8")
        args = ["--email-file", str(path)]
    assert main(["classify", *args]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {
        "category": "general",
        "summary": "The customer requests help.",
    }
    assert captured.err == ""


def test_cli_errors_have_nonzero_exit_and_no_traceback(monkeypatch, capsys):
    monkeypatch.delenv("MLCLOUD_API_KEY")
    assert main(["models"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "MLCLOUD_API_KEY" in captured.err
    assert "Traceback" not in captured.err


def test_env_file_does_not_override_exported_credentials(monkeypatch, tmp_path, capsys):
    env_file = tmp_path / "test.env"
    env_file.write_text("MLCLOUD_API_KEY=file-key\n", encoding="utf-8")

    def handle(request):
        assert request.headers["Authorization"] == "Bearer test-secret-never-print"
        return httpx.Response(200, json={"data": [{"id": "test-model"}]})

    monkeypatch.setattr(
        "model_regression.cli.MLCloudClient",
        lambda settings: MLCloudClient(settings, transport=httpx.MockTransport(handle)),
    )
    assert main(["--env-file", str(env_file), "models"]) == 0
    assert json.loads(capsys.readouterr().out) == ["test-model"]


@pytest.mark.parametrize("insecure", [False, True])
def test_cli_disables_verification_only_with_explicit_flag(monkeypatch, capsys, insecure):
    def create_client(settings):
        assert settings.verify_tls is (not insecure)
        return MLCloudClient(
            settings,
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, json={"data": [{"id": "test-model"}]})
            ),
        )

    monkeypatch.setattr("model_regression.cli.MLCloudClient", create_client)
    args = ["--insecure", "models"] if insecure else ["models"]
    assert main(args) == 0
    output = capsys.readouterr()
    assert json.loads(output.out) == ["test-model"]
    if insecure:
        assert "TLS certificate verification is disabled" in output.err
    else:
        assert output.err == ""
