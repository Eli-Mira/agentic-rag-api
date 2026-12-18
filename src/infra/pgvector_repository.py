"""PostgreSQL + pgvector repository: idempotent ingestion and hybrid search."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import psycopg
from psycopg import Connection
from psycopg.rows import dict_row

from domain.errors import RetrievalError
from domain.models import IngestResult, ScoredChunk
from infra.fusion import fused_top_k
from infra.repository import ChunkInput, content_hash


def _schema_statements(dimensions: int) -> tuple[str, ...]:
    if dimensions < 1:
        raise ValueError("dimensions must be >= 1")
    return (
        "CREATE EXTENSION IF NOT EXISTS vector",
        f"""
        CREATE TABLE IF NOT EXISTS documents (
            id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            source TEXT NOT NULL,
            chunk_index INT NOT NULL CHECK (chunk_index >= 0),
            content TEXT NOT NULL,
            embedding VECTOR({dimensions}) NOT NULL,
            content_hash TEXT NOT NULL UNIQUE,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """,
        """
        CREATE INDEX IF NOT EXISTS documents_embedding_hnsw
        ON documents USING hnsw (embedding vector_cosine_ops)
        """,
        """
        CREATE INDEX IF NOT EXISTS documents_content_fts
        ON documents USING gin (to_tsvector('english', content))
        """,
    )


_INSERT_SQL = """
INSERT INTO documents (source, chunk_index, content, embedding, content_hash)
VALUES (%s, %s, %s, %s::vector, %s)
ON CONFLICT (content_hash) DO NOTHING
"""

_VECTOR_SQL = """
SELECT id::text AS chunk_id, source, content
FROM documents
ORDER BY embedding <=> %s::vector
LIMIT %s
"""

_KEYWORD_SQL = """
SELECT id::text AS chunk_id, source, content
FROM documents
WHERE to_tsvector('english', content) @@ websearch_to_tsquery('english', %s)
ORDER BY ts_rank_cd(to_tsvector('english', content), websearch_to_tsquery('english', %s)) DESC
LIMIT %s
"""


def vector_literal(embedding: Sequence[float]) -> str:
    """pgvector's text input format; dimension/shape checks happen upstream."""
    return "[" + ",".join(f"{float(value):.8g}" for value in embedding) + "]"


class PgVectorRepository:
    """Sync repository; FastAPI runs sync routes in a thread pool, so it never
    blocks the event loop. Connections are opened per operation (no pool) -
    see the README limitations for the pooling upgrade path."""

    def __init__(self, dsn: str, *, dimensions: int = 1536, connect_timeout: int = 5) -> None:
        if not dsn.strip():
            raise ValueError("dsn must not be empty")
        self._dsn = dsn
        self._dimensions = dimensions
        self._connect_timeout = connect_timeout

    @contextmanager
    def _connect(self) -> Iterator[Connection[Any]]:
        try:
            conn = psycopg.connect(
                self._dsn, connect_timeout=self._connect_timeout, row_factory=dict_row
            )
        except psycopg.OperationalError as exc:
            raise RetrievalError("document store is unreachable") from exc
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def ensure_schema(self) -> None:
        try:
            with self._connect() as conn:
                for statement in _schema_statements(self._dimensions):
                    conn.execute(statement)
        except psycopg.Error as exc:
            raise RetrievalError("could not initialise the document store schema") from exc

    def ingest(self, chunks: Sequence[ChunkInput]) -> IngestResult:
        inserted = 0
        duplicates = 0
        for chunk in chunks:
            if len(chunk.embedding) != self._dimensions:
                raise ValueError(
                    f"embedding has {len(chunk.embedding)} dimensions, expected {self._dimensions}"
                )
        try:
            with self._connect() as conn:
                for chunk in chunks:
                    cursor = conn.execute(
                        _INSERT_SQL,
                        (
                            chunk.source,
                            chunk.chunk_index,
                            chunk.content,
                            vector_literal(chunk.embedding),
                            content_hash(chunk.content),
                        ),
                    )
                    if cursor.rowcount == 1:
                        inserted += 1
                    else:
                        duplicates += 1
        except psycopg.Error as exc:
            raise RetrievalError("document ingestion failed") from exc
        return IngestResult(inserted=inserted, duplicates=duplicates)

    def hybrid_search(
        self, query: str, embedding: Sequence[float], top_k: int
    ) -> list[ScoredChunk]:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        if len(embedding) != self._dimensions:
            raise ValueError(
                f"embedding has {len(embedding)} dimensions, expected {self._dimensions}"
            )
        candidates = max(top_k * 5, 20)
        try:
            with self._connect() as conn:
                vector_rows = conn.execute(
                    _VECTOR_SQL, (vector_literal(embedding), candidates)
                ).fetchall()
                keyword_rows = (
                    conn.execute(_KEYWORD_SQL, (query, query, candidates)).fetchall()
                    if query.strip()
                    else []
                )
        except psycopg.Error as exc:
            raise RetrievalError("document search failed") from exc

        by_id = {str(row["chunk_id"]): row for row in (*vector_rows, *keyword_rows)}
        fused = fused_top_k(
            [
                [str(row["chunk_id"]) for row in vector_rows],
                [str(row["chunk_id"]) for row in keyword_rows],
            ],
            limit=top_k,
        )
        return [
            ScoredChunk(
                chunk_id=chunk_id,
                source=str(by_id[chunk_id]["source"]),
                content=str(by_id[chunk_id]["content"]),
                score=score,
            )
            for chunk_id, score in fused
        ]
