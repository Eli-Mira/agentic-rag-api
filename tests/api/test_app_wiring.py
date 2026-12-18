"""End-to-end offline test of the real wiring (stub providers, in-memory store)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from api.main import create_app
from infra.config import Settings


def test_default_wiring_refuses_then_answers_after_ingestion() -> None:
    settings = Settings(
        _env_file=None,
        database_url=None,
        llm_provider="stub",
        embedding_provider="stub",
        top_k=3,
        relevance_threshold=0.5,
    )
    app = create_app(settings)

    with TestClient(app) as client:
        empty = client.post("/v1/query", json={"question": "anything at all"})
        ingest = client.post(
            "/v1/documents",
            json={
                "source": "docs/rate.md",
                "chunks": ["The token bucket limiter rejects excess requests with 429."],
            },
        )
        answered = client.post(
            "/v1/query", json={"question": "How does the token bucket limiter work?"}
        )

    assert empty.status_code == 200
    assert empty.json()["route_taken"] == "refused"
    assert empty.json()["citations"] == []

    assert ingest.status_code == 201
    assert ingest.json() == {"inserted": 1, "duplicates": 0}

    assert answered.status_code == 200
    body = answered.json()
    assert body["route_taken"] == "local"
    assert body["citations"]
    assert body["citations"][0]["source"] == "docs/rate.md"
    assert body["confidence"] > 0
