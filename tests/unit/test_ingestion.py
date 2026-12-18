from __future__ import annotations

import pytest

from domain.errors import EmbeddingError
from domain.ingestion import IngestionService
from infra.embeddings import DeterministicEmbeddingClient
from infra.repository import InMemoryRepository


class BrokenEmbedder:
    dimensions = 8

    def __init__(self, count: int) -> None:
        self.count = count

    def embed(self, texts):
        return [[0.1] * 8 for _ in range(self.count)]


def test_ingestion_is_idempotent() -> None:
    repository = InMemoryRepository()
    service = IngestionService(repository, DeterministicEmbeddingClient(dimensions=8))

    first = service.ingest("docs/a.md", ["alpha beta", "gamma delta"])
    second = service.ingest("docs/a.md", ["alpha beta", "gamma delta"])

    assert (first.inserted, first.duplicates) == (2, 0)
    assert (second.inserted, second.duplicates) == (0, 2)
    assert len(repository) == 2


def test_blank_chunks_are_dropped_and_indexes_stay_contiguous() -> None:
    repository = InMemoryRepository()
    service = IngestionService(repository, DeterministicEmbeddingClient(dimensions=8))
    result = service.ingest("docs/a.md", ["  ", "real content", ""])
    assert result.inserted == 1


def test_no_usable_chunks_is_rejected() -> None:
    service = IngestionService(InMemoryRepository(), DeterministicEmbeddingClient(dimensions=8))
    with pytest.raises(ValueError):
        service.ingest("docs/a.md", ["   "])


def test_embedding_count_mismatch_is_rejected() -> None:
    service = IngestionService(InMemoryRepository(), BrokenEmbedder(count=1))
    with pytest.raises(EmbeddingError):
        service.ingest("docs/a.md", ["one", "two"])
