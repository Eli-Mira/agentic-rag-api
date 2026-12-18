"""Ingestion use case: embed chunks, then hand them to the repository."""

from __future__ import annotations

from collections.abc import Sequence

from domain.errors import EmbeddingError
from domain.models import IngestResult
from infra.embeddings import EmbeddingClient
from infra.repository import ChunkInput, Repository


class IngestionService:
    def __init__(self, repository: Repository, embedder: EmbeddingClient) -> None:
        self._repository = repository
        self._embedder = embedder

    def ingest(self, source: str, texts: Sequence[str]) -> IngestResult:
        cleaned = [text.strip() for text in texts if text.strip()]
        if not cleaned:
            raise ValueError("no non-empty chunks to ingest")

        embeddings = self._embedder.embed(cleaned)
        if len(embeddings) != len(cleaned):
            raise EmbeddingError("embedding count does not match chunk count")

        chunks = [
            ChunkInput(source=source, chunk_index=index, content=text, embedding=embedding)
            for index, (text, embedding) in enumerate(zip(cleaned, embeddings, strict=True))
        ]
        return self._repository.ingest(chunks)
