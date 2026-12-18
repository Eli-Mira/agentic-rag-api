from __future__ import annotations

import pytest

from infra.embeddings import DeterministicEmbeddingClient
from infra.repository import ChunkInput, InMemoryRepository, content_hash


def _chunk(content: str, source: str = "docs/a.md", index: int = 0, dims: int = 8) -> ChunkInput:
    embedder = DeterministicEmbeddingClient(dimensions=dims)
    return ChunkInput(
        source=source,
        chunk_index=index,
        content=content,
        embedding=embedder.embed([content])[0],
    )


def test_content_hash_is_stable_sha256_hex() -> None:
    digest = content_hash("hello")
    assert digest == content_hash("hello")
    assert len(digest) == 64
    assert digest != content_hash("hello!")


def test_ingest_is_idempotent_by_content_hash() -> None:
    repo = InMemoryRepository()
    first = repo.ingest([_chunk("Postgres pools connections."), _chunk("Redis caches responses.")])
    assert (first.inserted, first.duplicates) == (2, 0)

    second = repo.ingest([_chunk("Postgres pools connections.")])
    assert (second.inserted, second.duplicates) == (0, 1)
    assert len(repo) == 2


def test_hybrid_search_returns_keyword_and_vector_candidates() -> None:
    repo = InMemoryRepository()
    embedder = DeterministicEmbeddingClient(dimensions=8)
    repo.ingest(
        [
            _chunk("Token bucket rate limiting rejects excess requests.", source="docs/rate.md"),
            _chunk("Kubernetes pods are scheduled onto nodes.", source="docs/k8s.md"),
        ]
    )
    hits = repo.hybrid_search(
        "token bucket rate limiting", embedder.embed(["token bucket rate limiting"])[0], top_k=2
    )
    assert hits
    assert hits[0].source == "docs/rate.md"
    assert all(hit.score > 0 for hit in hits)


def test_hybrid_search_on_empty_index_returns_nothing() -> None:
    repo = InMemoryRepository()
    assert repo.hybrid_search("anything", [0.1] * 8, top_k=5) == []


def test_hybrid_search_validates_top_k() -> None:
    repo = InMemoryRepository()
    with pytest.raises(ValueError):
        repo.hybrid_search("q", [0.1] * 8, top_k=0)


def test_deterministic_embeddings_are_normalised_and_stable() -> None:
    embedder = DeterministicEmbeddingClient(dimensions=16)
    first = embedder.embed(["token bucket"])[0]
    second = embedder.embed(["token bucket"])[0]
    assert first == second
    assert len(first) == 16
    assert sum(v * v for v in first) == pytest.approx(1.0)
    assert embedder.embed(["!!!"])[0] == [0.0] * 16
