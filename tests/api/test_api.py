from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from api.main import Services, create_app
from domain.errors import (
    CitationValidationError,
    EmbeddingError,
    LLMError,
    LLMOutputError,
    LLMTimeoutError,
    RetrievalError,
)
from domain.ingestion import IngestionService
from domain.service import RagService
from infra.config import Settings
from infra.embeddings import DeterministicEmbeddingClient
from infra.repository import InMemoryRepository


class CannedGraph:
    def __init__(self, state: dict[str, Any] | None = None, error: Exception | None = None) -> None:
        self.state = state or {}
        self.error = error

    def invoke(self, input: dict[str, Any]) -> dict[str, Any]:
        if self.error is not None:
            raise self.error
        return dict(self.state)


def make_client(graph: CannedGraph) -> TestClient:
    services = Services(
        rag=RagService(graph, clock=lambda: 1.0),
        ingestion=IngestionService(
            InMemoryRepository(), DeterministicEmbeddingClient(dimensions=8)
        ),
    )
    return TestClient(create_app(services=services))


def test_healthz() -> None:
    with make_client(CannedGraph()) as client:
        response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_query_response_matches_the_contract() -> None:
    state = {
        "route": "local",
        "answer": "Use RRF.",
        "citations": [
            {"chunk_id": "c1", "source": "docs/rrf.md", "snippet": "RRF fuses rankings."}
        ],
        "confidence": 0.8,
    }
    with make_client(CannedGraph(state)) as client:
        response = client.post("/v1/query", json={"question": "What fuses rankings?"})

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"answer", "citations", "route_taken", "confidence", "latency_ms"}
    assert body["route_taken"] == "local"
    assert body["latency_ms"] == 0
    assert set(body["citations"][0]) == {"chunk_id", "source", "snippet"}


def test_missing_service_returns_the_typed_503_envelope() -> None:
    client = TestClient(create_app(Settings(_env_file=None)))  # no lifespan: nothing is wired
    query = client.post("/v1/query", json={"question": "q"})
    ingest = client.post("/v1/documents", json={"source": "s", "chunks": ["c"]})

    for response in (query, ingest):
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "service_unavailable"
        assert set(response.json()["error"]) == {"code", "message"}


def test_query_rejects_blank_and_extra_fields() -> None:
    with make_client(CannedGraph()) as client:
        blank = client.post("/v1/query", json={"question": "   "})
        extra = client.post("/v1/query", json={"question": "q", "model": "gpt"})
        missing = client.post("/v1/query", json={})
    for response in (blank, extra, missing):
        assert response.status_code == 422
        body = response.json()
        assert body["error"]["code"] == "validation_error"
        assert set(body["error"]) == {"code", "message"}


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (CitationValidationError("bad citation"), 502, "citation_validation_failed"),
        (LLMOutputError("bad json"), 502, "llm_invalid_output"),
        (LLMError("upstream failed"), 502, "llm_error"),
        (LLMTimeoutError("slow"), 504, "llm_timeout"),
        (RetrievalError("db down"), 503, "retrieval_unavailable"),
        (EmbeddingError("embed down"), 503, "embedding_unavailable"),
    ],
)
def test_query_maps_typed_errors(error: Exception, status: int, code: str) -> None:
    with make_client(CannedGraph(error=error)) as client:
        response = client.post("/v1/query", json={"question": "q"})

    assert response.status_code == status
    body = response.json()
    assert body["error"]["code"] == code
    assert set(body["error"]) == {"code", "message"}
    assert "Traceback" not in response.text


def test_ingest_is_idempotent_and_validated() -> None:
    with make_client(CannedGraph()) as client:
        payload = {"source": "docs/a.md", "chunks": ["alpha beta", "gamma delta"]}
        first = client.post("/v1/documents", json=payload)
        second = client.post("/v1/documents", json=payload)
        blank_chunk = client.post("/v1/documents", json={"source": "docs/a.md", "chunks": ["  "]})
        no_chunks = client.post("/v1/documents", json={"source": "docs/a.md", "chunks": []})

    assert first.status_code == 201
    assert first.json() == {"inserted": 2, "duplicates": 0}
    assert second.status_code == 201
    assert second.json() == {"inserted": 0, "duplicates": 2}
    for response in (blank_chunk, no_chunks):
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "validation_error"
