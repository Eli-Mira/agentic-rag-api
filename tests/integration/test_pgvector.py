"""Postgres + pgvector integration tests.

Skipped unless DATABASE_URL is set (CI provides a pgvector service container).
Rows created here are deleted afterwards by content hash.
"""

from __future__ import annotations

import os
import uuid

import psycopg
import pytest

from infra.embeddings import DeterministicEmbeddingClient
from infra.pgvector_repository import PgVectorRepository
from infra.repository import ChunkInput, content_hash

DATABASE_URL = os.environ.get("DATABASE_URL")
DIMENSIONS = 8

pytestmark = pytest.mark.skipif(
    not DATABASE_URL, reason="DATABASE_URL not set; Postgres integration test skipped"
)


def test_pgvector_ingest_is_idempotent_and_searchable() -> None:
    assert DATABASE_URL is not None
    repository = PgVectorRepository(DATABASE_URL, dimensions=DIMENSIONS)
    repository.ensure_schema()
    embedder = DeterministicEmbeddingClient(dimensions=DIMENSIONS)

    marker = f"integration-{uuid.uuid4()}"
    content = f"The {marker} token bucket limiter rejects excess requests."
    chunk = ChunkInput(
        source=f"tests/{marker}.md",
        chunk_index=0,
        content=content,
        embedding=embedder.embed([content])[0],
    )

    try:
        first = repository.ingest([chunk])
        second = repository.ingest([chunk])
        assert (first.inserted, first.duplicates) == (1, 0)
        assert (second.inserted, second.duplicates) == (0, 1)

        hits = repository.hybrid_search(marker, chunk.embedding, top_k=5)
        assert any(hit.content == content for hit in hits)

        # Hostile query text must be treated as data, not SQL / tsquery syntax.
        hostile = repository.hybrid_search("'; DROP TABLE documents; --", chunk.embedding, top_k=1)
        assert isinstance(hostile, list)
    finally:
        with psycopg.connect(DATABASE_URL) as conn:
            conn.execute("DELETE FROM documents WHERE content_hash = %s", (content_hash(content),))
