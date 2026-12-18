from __future__ import annotations

import httpx
import pytest

from domain.errors import EmbeddingError
from infra.embeddings import OpenAIEmbeddingClient


def _client(handler: httpx.MockTransportHandler) -> OpenAIEmbeddingClient:
    return OpenAIEmbeddingClient(
        base_url="https://embed.test/v1",
        api_key="test-key",
        model="test-embed",
        dimensions=3,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def test_embed_orders_rows_by_index() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://embed.test/v1/embeddings"
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.0, 1.0, 0.0]},
                    {"index": 0, "embedding": [1.0, 0.0, 0.0]},
                ]
            },
        )

    assert _client(handler).embed(["a", "b"]) == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]


def test_embed_empty_input_makes_no_request() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("should not be called")

    assert _client(handler).embed([]) == []


def test_embed_rejects_wrong_shape() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 2.0]}]})

    with pytest.raises(EmbeddingError):
        _client(handler).embed(["a"])


def test_embed_rejects_wrong_count() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 2.0, 3.0]}]})

    with pytest.raises(EmbeddingError):
        _client(handler).embed(["a", "b"])


def test_embed_maps_http_error_and_malformed_body() -> None:
    def status_error(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "unavailable"})

    def malformed(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"nope": True})

    with pytest.raises(EmbeddingError):
        _client(status_error).embed(["a"])
    with pytest.raises(EmbeddingError):
        _client(malformed).embed(["a"])


def test_embed_maps_timeout() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(EmbeddingError):
        _client(handler).embed(["a"])
