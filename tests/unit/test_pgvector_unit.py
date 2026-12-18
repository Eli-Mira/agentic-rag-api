from __future__ import annotations

import pytest

from infra.pgvector_repository import PgVectorRepository, vector_literal
from infra.repository import ChunkInput


def test_vector_literal_uses_pgvector_text_format() -> None:
    assert vector_literal([1.0, 0.5, -0.25]) == "[1,0.5,-0.25]"


def test_blank_dsn_is_rejected() -> None:
    with pytest.raises(ValueError):
        PgVectorRepository("   ")


def test_dimension_mismatch_is_rejected_before_connecting() -> None:
    repository = PgVectorRepository("postgresql://unused", dimensions=3)
    chunk = ChunkInput(source="s", chunk_index=0, content="c", embedding=[1.0, 2.0])
    with pytest.raises(ValueError):
        repository.ingest([chunk])
    with pytest.raises(ValueError):
        repository.hybrid_search("q", [1.0, 2.0], top_k=1)


def test_invalid_top_k_is_rejected_before_connecting() -> None:
    repository = PgVectorRepository("postgresql://unused", dimensions=2)
    with pytest.raises(ValueError):
        repository.hybrid_search("q", [1.0, 2.0], top_k=0)
