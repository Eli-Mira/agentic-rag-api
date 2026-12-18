"""Shared fakes and helpers. No test here touches the network or a database."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from domain.models import Citation, GeneratedAnswer, GradedChunk, ScoredChunk
from domain.ports import Generator, Grader, Retriever, WebSearcher


def make_chunk(
    chunk_id: str = "chunk-1",
    content: str = "Postgres full-text search ranks documents with ts_rank_cd.",
    source: str = "docs/search.md",
    score: float = 0.9,
) -> ScoredChunk:
    return ScoredChunk(chunk_id=chunk_id, source=source, content=content, score=score)


class FakeRetriever(Retriever):
    def __init__(self, chunks: Sequence[ScoredChunk]) -> None:
        self.chunks = list(chunks)
        self.queries: list[str] = []

    def retrieve(self, question: str) -> list[ScoredChunk]:
        self.queries.append(question)
        return list(self.chunks)


class FakeGrader(Grader):
    """Assigns the same relevance to every chunk, or a per-id mapping."""

    def __init__(self, relevance: float = 0.9, by_id: dict[str, float] | None = None) -> None:
        self.relevance = relevance
        self.by_id = by_id or {}
        self.calls: list[tuple[str, list[ScoredChunk]]] = []

    def grade(self, question: str, chunks: Sequence[ScoredChunk]) -> list[GradedChunk]:
        self.calls.append((question, list(chunks)))
        return [
            GradedChunk(
                chunk=chunk,
                relevance=self.by_id.get(chunk.chunk_id, self.relevance),
            )
            for chunk in chunks
        ]


class FakeWebSearch(WebSearcher):
    def __init__(
        self, chunks: Sequence[ScoredChunk] | None = None, error: Exception | None = None
    ) -> None:
        self.chunks = list(chunks or [])
        self.error = error
        self.calls: list[str] = []

    def search(self, question: str) -> list[ScoredChunk]:
        self.calls.append(question)
        if self.error is not None:
            raise self.error
        return list(self.chunks)


class FakeGenerator(Generator):
    def __init__(self, confidence: float = 0.8, cite_all: bool = True) -> None:
        self.confidence = confidence
        self.cite_all = cite_all
        self.calls: list[tuple[str, list[ScoredChunk]]] = []
        self.retrieved_calls: list[list[ScoredChunk] | None] = []

    def generate(
        self,
        question: str,
        chunks: Sequence[ScoredChunk],
        *,
        retrieved: Sequence[ScoredChunk] | None = None,
    ) -> GeneratedAnswer:
        self.calls.append((question, list(chunks)))
        self.retrieved_calls.append(None if retrieved is None else list(retrieved))
        cited = list(chunks) if self.cite_all else list(chunks)[:1]
        return GeneratedAnswer(
            answer=f"Answer to: {question}",
            citations=[
                Citation(chunk_id=c.chunk_id, source=c.source, snippet=c.content[:40])
                for c in cited
            ],
            confidence=self.confidence,
        )


@pytest.fixture
def chunk() -> ScoredChunk:
    return make_chunk()
