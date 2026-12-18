from __future__ import annotations

import httpx
import pytest

from domain.errors import WebSearchError
from infra.web_search import HttpWebSearch, StubWebSearch


def test_stub_web_search_filters_by_overlap_and_caps_results() -> None:
    search = StubWebSearch(
        [
            ("https://example.com/k8s", "Kubernetes PodDisruptionBudget limits evictions."),
            ("https://example.com/unrelated", "Baking sourdough needs a warm kitchen."),
        ],
        min_score=0.5,
        top_k=1,
    )
    hits = search.search("How does a Kubernetes PodDisruptionBudget limit evictions?")
    assert len(hits) == 1
    assert hits[0].source == "https://example.com/k8s"
    assert hits[0].chunk_id == "web-0"


def test_stub_web_search_returns_nothing_below_threshold() -> None:
    search = StubWebSearch([("https://example.com/a", "unrelated content")])
    assert search.search("Kubernetes evictions") == []


def _client(handler: httpx.MockTransportHandler) -> HttpWebSearch:
    return HttpWebSearch(
        url="https://search.test/results",
        api_key="test-key",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def test_http_web_search_shapes_results() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["q"] == "k8s pdb"
        assert request.headers["authorization"] == "Bearer test-key"
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "K8s docs",
                        "url": "https://example.com/pdb",
                        "content": "PDBs limit evictions.",
                    },
                    {"title": "no url", "content": "skipped"},
                    {"title": "empty", "url": "https://example.com/empty", "content": ""},
                ]
            },
        )

    hits = _client(handler).search("k8s pdb")
    assert [hit.source for hit in hits] == ["https://example.com/pdb"]
    assert hits[0].score == 1.0


def test_http_web_search_maps_failures() -> None:
    def status_error(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    def malformed(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=["not", "an", "object"])

    with pytest.raises(WebSearchError):
        _client(status_error).search("q")
    with pytest.raises(WebSearchError):
        _client(malformed).search("q")


def test_http_web_search_maps_timeout() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(WebSearchError):
        _client(handler).search("q")
