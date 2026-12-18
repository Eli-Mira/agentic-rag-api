"""Document repository: protocol, content hashing and an in-memory implementation."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Protocol

from pydantic import BaseModel, Field

from domain.models import IngestResult, ScoredChunk
from domain.text import cosine_similarity, tokenize
from infra.fusion import fused_top_k


def content_hash(content: str) -> str:
    """Stable SHA-256 of a chunk's text, used as the ingestion idempotency key."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


class ChunkInput(BaseModel):
    """One chunk to ingest. ``embedding`` must match the store's dimension."""

    model_config = {"frozen": True}

    source: str = Field(min_length=1, max_length=500)
    chunk_index: int = Field(ge=0)
    content: str = Field(min_length=1)
    embedding: list[float] = Field(min_length=1)


class Repository(Protocol):
    def ingest(self, chunks: Sequence[ChunkInput]) -> IngestResult:
        """Insert chunks, skipping ones whose content hash already exists."""
        ...

    def hybrid_search(
        self, query: str, embedding: Sequence[float], top_k: int
    ) -> list[ScoredChunk]:
        """Keyword + vector candidates fused with RRF."""
        ...


class _Record(BaseModel):
    model_config = {"frozen": True}

    chunk_id: str
    source: str
    chunk_index: int
    content: str
    embedding: list[float]


class InMemoryRepository:
    """Offline repository for tests and the deterministic evaluation harness.

    Keyword ranking is term-frequency overlap and vector ranking is cosine
    similarity; both feed the same RRF fusion the Postgres repository uses.
    """

    def __init__(self) -> None:
        self._records: dict[str, _Record] = {}  # keyed by content hash

    def __len__(self) -> int:
        return len(self._records)

    def ingest(self, chunks: Sequence[ChunkInput]) -> IngestResult:
        inserted = 0
        duplicates = 0
        for chunk in chunks:
            digest = content_hash(chunk.content)
            if digest in self._records:
                duplicates += 1
                continue
            self._records[digest] = _Record(
                chunk_id=f"mem-{digest[:16]}",
                source=chunk.source,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                embedding=list(chunk.embedding),
            )
            inserted += 1
        return IngestResult(inserted=inserted, duplicates=duplicates)

    def hybrid_search(
        self, query: str, embedding: Sequence[float], top_k: int
    ) -> list[ScoredChunk]:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        records = list(self._records.values())
        if not records:
            return []

        terms = tokenize(query)
        keyword_ranked = sorted(
            (
                (record.chunk_id, sum(record.content.lower().count(t) for t in terms))
                for record in records
            ),
            key=lambda pair: (-pair[1], pair[0]),
        )
        keyword_ids = [chunk_id for chunk_id, hits in keyword_ranked if hits > 0]

        query_vector = list(embedding)
        vector_ids = [
            record.chunk_id
            for record in sorted(
                records,
                key=lambda record: (
                    -cosine_similarity(query_vector, record.embedding),
                    record.chunk_id,
                ),
            )
        ]

        by_id = {record.chunk_id: record for record in records}
        return [
            ScoredChunk(
                chunk_id=chunk_id,
                source=by_id[chunk_id].source,
                content=by_id[chunk_id].content,
                score=score,
            )
            for chunk_id, score in fused_top_k([keyword_ids, vector_ids], limit=top_k)
        ]
