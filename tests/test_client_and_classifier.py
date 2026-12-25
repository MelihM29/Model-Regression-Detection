import json
import ssl
from dataclasses import replace

import httpx
import pytest
from pydantic import ValidationError

from model_regression import MLCloudClient, classify_email, load_prompt
from model_regression.errors import InvalidModelOutputError, ProviderError
from model_regression.models import GenerationConfig


def chat_response(content, *, finish_reason="stop", **message_fields):
    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "finish_reason": finish_reason,
                    "message": {"content": content, **message_fields},
                }
            ],
            "model": "test-model",
            "usage": {"prompt_tokens": 30, "completion_tokens": 10},
        },
    )


def test_classifier_sends_correct_request_and_returns_typed_output(settings, prompt):
    def handle(request):
        assert request.url == "https://mlcloud.test/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer test-secret-never-print"
        payload = json.loads(request.content)
        assert payload["model"] == "test-model"
        assert payload["response_format"] == {"type": "json_object"}
        assert payload["temperature"] == 0
        assert payload["messages"][0] == {"role": "system", "content": prompt.system_prompt}
        assert json.loads(payload["messages"][-1]["content"]) == {"email": "I was charged twice."}
        return chat_response('{"category":"billing","summary":"The customer was charged twice."}')

    with MLCloudClient(settings, transport=httpx.MockTransport(handle)) as client:
        output = classify_email("I was charged twice.", prompt, client=client)
    assert output.category == "billing"
    assert set(output.model_dump()) == {"category", "summary"}


def test_few_shot_examples_are_chat_pairs_not_instructions(settings):
    prompt = load_prompt("prompts/v1.1.0.yaml")

    def handle(request):
        messages = json.loads(request.content)["messages"]
        assert [m["role"] for m in messages] == ["system"] + ["user", "assistant"] * 4 + ["user"]
        assert json.loads(messages[2]["content"])["category"] == "billing"
        assert json.loads(messages[-1]["content"])["email"] == "A new email."
        return chat_response('{"category":"general","summary":"The customer sends a message."}')

    with MLCloudClient(settings, transport=httpx.MockTransport(handle)) as client:
        classify_email("A new email.", prompt, client=client)


@pytest.mark.parametrize("mode", ["json_object", "json_schema", "text"])
def test_response_format_is_explicit_and_versioned(settings, prompt, mode):
    prompt = replace(prompt, generation=GenerationConfig(response_format=mode))

    def handle(request):
        payload = json.loads(request.content)
        if mode == "text":
            assert "response_format" not in payload
        else:
            assert payload["response_format"]["type"] == mode
        if mode == "json_schema":
            schema = payload["response_format"]["json_schema"]["schema"]
            assert schema["additionalProperties"] is False
            assert set(schema["required"]) == {"category", "summary"}
        return chat_response('{"category":"general","summary":"The customer asks a question."}')

    with MLCloudClient(settings, transport=httpx.MockTransport(handle)) as client:
        classify_email("A question.", prompt, client=client)


@pytest.mark.parametrize(
    "content",
    [
        "not JSON",
        '```json\n{"category":"billing","summary":"A request."}\n```',
        '{"category":"other","summary":"A request."}',
        '{"category":"billing"}',
        '{"category":"billing","summary":"A request.","confidence":0.9}',
        '{"category":"billing","summary":123}',
        '[{"category":"billing","summary":"A request."}]',
        '{"category":"billing","summary":"A request."} trailing text',
    ],
)
def test_invalid_model_output_is_not_repaired(settings, prompt, content):
    with MLCloudClient(
        settings, transport=httpx.MockTransport(lambda request: chat_response(content))
    ) as client:
        with pytest.raises(InvalidModelOutputError):
            classify_email("A customer email.", prompt, client=client)


@pytest.mark.parametrize(
    "response",
    [
        chat_response(None),
        chat_response(" "),
        chat_response('{"category":"billing","summary":"Valid-looking."}', finish_reason="length"),
        chat_response("{}", refusal="Cannot comply"),
        chat_response("{}", tool_calls=[{"id": "call-1"}]),
    ],
)
def test_incomplete_or_refused_output_fails(settings, prompt, response):
    with MLCloudClient(settings, transport=httpx.MockTransport(lambda request: response)) as client:
        with pytest.raises(InvalidModelOutputError):
            classify_email("An email.", prompt, client=client)


@pytest.mark.parametrize("payload", [{"choices": []}, {}, {"choices": [{}]}])
def test_invalid_response_envelope_fails(settings, prompt, payload):
    with MLCloudClient(
        settings, transport=httpx.MockTransport(lambda request: httpx.Response(200, json=payload))
    ) as client:
        with pytest.raises(ProviderError):
            classify_email("An email.", prompt, client=client)


@pytest.mark.parametrize("status", [301, 400, 401, 403, 404, 429, 500, 503])
def test_http_errors_do_not_retry_fallback_or_expose_raw_bodies(settings, prompt, status):
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(status, text="private-provider-body", headers={"Location": "/other"})

    with MLCloudClient(settings, transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(ProviderError) as error:
            classify_email("private-customer-email", prompt, client=client)
    assert len(calls) == 1
    assert f"HTTP {status}" in str(error.value)
    for private_value in [
        "private-provider-body",
        "private-customer-email",
        "test-secret-never-print",
    ]:
        assert private_value not in str(error.value)


@pytest.mark.parametrize("exception", [httpx.ReadTimeout, httpx.ConnectError])
def test_network_errors_are_reported(settings, prompt, exception):
    def handle(request):
        raise exception("private-transport-details", request=request)

    with MLCloudClient(settings, transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(ProviderError) as error:
            classify_email("An email.", prompt, client=client)
    assert "private-transport-details" not in str(error.value)


def test_non_json_provider_response_fails(settings, prompt):
    with MLCloudClient(
        settings, transport=httpx.MockTransport(lambda request: httpx.Response(200, text="<html>"))
    ) as client:
        with pytest.raises(ProviderError, match="not JSON"):
            classify_email("An email.", prompt, client=client)


def test_certificate_failure_is_actionable_without_exposing_details(settings, prompt):
    def handle(request):
        certificate_error = ssl.SSLCertVerificationError("private-certificate-details")
        raise httpx.ConnectError(
            "private-transport-details", request=request
        ) from certificate_error

    with MLCloudClient(settings, transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(ProviderError, match="TLS certificate verification failed") as error:
            classify_email("An email.", prompt, client=client)
    assert "private-certificate-details" not in str(error.value)
    assert "private-transport-details" not in str(error.value)


def test_invalid_input_never_reaches_provider(settings, prompt):
    def handle(request):
        pytest.fail("Invalid email input must fail before an HTTP request")

    with MLCloudClient(settings, transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(ValidationError):
            classify_email(" ", prompt, client=client)


def test_models_are_discovered_without_requiring_a_selected_model(settings):
    settings = settings.model_copy(update={"model": None})

    def handle(request):
        assert request.url.path == "/v1/models"
        return httpx.Response(200, json={"data": [{"id": "b"}, {"id": "a"}, {"id": "a"}]})

    with MLCloudClient(settings, transport=httpx.MockTransport(handle)) as client:
        assert client.list_models() == ["a", "b"]


@pytest.mark.parametrize("verify_tls", [True, False])
def test_http_client_receives_explicit_tls_setting(settings, monkeypatch, verify_tls):
    actual_http_client = httpx.Client
    observed_settings = []

    def create_http_client(**kwargs):
        observed_settings.append(kwargs["verify"])
        kwargs["transport"] = httpx.MockTransport(
            lambda request: httpx.Response(200, json={"data": []})
        )
        return actual_http_client(**kwargs)

    assert settings.verify_tls is True
    monkeypatch.setattr("model_regression.client.httpx.Client", create_http_client)
    with MLCloudClient(settings.model_copy(update={"verify_tls": verify_tls})) as client:
        assert client.list_models() == []
    assert observed_settings == [verify_tls]
