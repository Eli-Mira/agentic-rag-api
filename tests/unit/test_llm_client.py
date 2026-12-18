from __future__ import annotations

import json

import httpx
import pytest

from domain.errors import LLMError, LLMTimeoutError
from infra.llm import OpenAICompatibleLLM


def _llm(handler: httpx.MockTransportHandler, **kwargs) -> OpenAICompatibleLLM:
    return OpenAICompatibleLLM(
        base_url="https://llm.test/v1",
        api_key="test-key",
        model="test-model",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        **kwargs,
    )


def test_complete_sends_request_and_accounts_cost() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers["authorization"]
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"grades": []}'}}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
            },
        )

    llm = _llm(handler, input_price_per_1m=2.0, output_price_per_1m=4.0)
    completion = llm.complete(system="system text", user="user text")

    assert completion.text == '{"grades": []}'
    assert completion.prompt_tokens == 1000
    assert completion.completion_tokens == 500
    assert completion.cost_usd == pytest.approx(0.004)
    assert llm.spent_usd == pytest.approx(0.004)
    assert captured["url"] == "https://llm.test/v1/chat/completions"
    assert captured["auth"] == "Bearer test-key"
    body = captured["body"]
    assert isinstance(body, dict)
    assert body["model"] == "test-model"
    assert body["temperature"] == 0.0
    assert body["messages"] == [
        {"role": "system", "content": "system text"},
        {"role": "user", "content": "user text"},
    ]


def test_complete_maps_timeout() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(LLMTimeoutError):
        _llm(handler).complete(system="s", user="u")


def test_complete_maps_transport_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    with pytest.raises(LLMError):
        _llm(handler).complete(system="s", user="u")


def test_complete_maps_http_status_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="upstream exploded: secret stack trace")

    with pytest.raises(LLMError) as excinfo:
        _llm(handler).complete(system="s", user="u")
    assert "secret stack trace" not in str(excinfo.value)


def test_complete_maps_malformed_json() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not json")

    with pytest.raises(LLMError):
        _llm(handler).complete(system="s", user="u")


def test_complete_rejects_missing_choices_and_empty_content() -> None:
    def no_choices(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": []})

    def empty_content(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "  "}}]})

    with pytest.raises(LLMError):
        _llm(no_choices).complete(system="s", user="u")
    with pytest.raises(LLMError):
        _llm(empty_content).complete(system="s", user="u")
