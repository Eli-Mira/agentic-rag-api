from __future__ import annotations

import pytest

from infra.embeddings import DeterministicEmbeddingClient
from infra.repository import ChunkInput, InMemoryRepository
from infra.retrieval import HybridRetriever


def _repository() -> InMemoryRepository:
    embedder = DeterministicEmbeddingClient(dimensions=8)
    repository = InMemoryRepository()
    repository.ingest(
        [
            ChunkInput(
                source="docs/rate.md",
                chunk_index=0,
                content="Token bucket rate limiting rejects excess requests.",
                embedding=embedder.embed(["Token bucket rate limiting rejects excess requests."])[
                    0
                ],
            ),
            ChunkInput(
                source="docs/k8s.md",
                chunk_index=0,
                content="Kubernetes schedules pods onto nodes.",
                embedding=embedder.embed(["Kubernetes schedules pods onto nodes."])[0],
            ),
        ]
    )
    return repository


def test_retriever_embeds_the_question_and_applies_top_k() -> None:
    retriever = HybridRetriever(_repository(), DeterministicEmbeddingClient(dimensions=8), top_k=1)
    hits = retriever.retrieve("token bucket rate limiting")
    assert len(hits) == 1
    assert hits[0].source == "docs/rate.md"


def test_retriever_rejects_invalid_top_k() -> None:
    with pytest.raises(ValueError):
        HybridRetriever(_repository(), DeterministicEmbeddingClient(dimensions=8), top_k=0)
