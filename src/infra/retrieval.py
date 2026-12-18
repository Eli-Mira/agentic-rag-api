"""Hybrid retriever: question -> embedding -> fused repository search."""

from __future__ import annotations

from domain.models import ScoredChunk
from infra.embeddings import EmbeddingClient
from infra.repository import Repository


class HybridRetriever:
    def __init__(self, repository: Repository, embedder: EmbeddingClient, top_k: int = 6) -> None:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        self._repository = repository
        self._embedder = embedder
        self._top_k = top_k

    def retrieve(self, question: str) -> list[ScoredChunk]:
        embedding = self._embedder.embed([question])[0]
        return self._repository.hybrid_search(question, embedding, top_k=self._top_k)
