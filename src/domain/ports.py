"""Ports the LangGraph state machine depends on.

The graph is constructed with these protocols, so tests can inject fakes and
the infrastructure layer supplies real implementations without the domain
importing FastAPI, psycopg or httpx.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from domain.models import GeneratedAnswer, GradedChunk, ScoredChunk


class Retriever(Protocol):
    def retrieve(self, question: str) -> list[ScoredChunk]:
        """Return the top-k candidate chunks for a question."""
        ...


class Grader(Protocol):
    def grade(self, question: str, chunks: Sequence[ScoredChunk]) -> list[GradedChunk]:
        """Score each chunk's relevance to the question, in [0, 1]."""
        ...


class WebSearcher(Protocol):
    def search(self, question: str) -> list[ScoredChunk]:
        """Return web chunks that plausibly answer the question."""
        ...


class Generator(Protocol):
    def generate(
        self,
        question: str,
        chunks: Sequence[ScoredChunk],
        *,
        retrieved: Sequence[ScoredChunk] | None = None,
    ) -> GeneratedAnswer:
        """Produce an answer whose citations are a subset of the retrieved set.

        ``chunks`` is what the prompt shows; ``retrieved`` (when given) is the
        full set a citation may legitimately refer to. It defaults to ``chunks``.
        """
        ...
