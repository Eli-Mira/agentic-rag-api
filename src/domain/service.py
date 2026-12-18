"""RAG service: runs the graph and shapes the public answer contract."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, Protocol

from domain.graph import REFUSAL_ANSWER
from domain.models import RagAnswer


class RunnableGraph(Protocol):
    def invoke(self, input: dict[str, Any]) -> dict[str, Any]:
        """Run the graph once and return the final state."""
        ...


class RagService:
    def __init__(
        self,
        graph: RunnableGraph,
        *,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._graph = graph
        self._clock = clock

    def answer(self, question: str) -> RagAnswer:
        if not question.strip():
            raise ValueError("question must not be blank")

        started = self._clock()
        state = self._graph.invoke({"question": question})
        latency_ms = max(0, round((self._clock() - started) * 1000))

        return RagAnswer(
            answer=state.get("answer") or REFUSAL_ANSWER,
            citations=state.get("citations") or [],
            route_taken=state.get("route", "refused"),
            confidence=state.get("confidence", 0.0),
            latency_ms=latency_ms,
        )
