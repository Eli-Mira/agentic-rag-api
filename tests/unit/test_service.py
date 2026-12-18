from __future__ import annotations

import pytest

from domain.graph import GraphDeps, build_rag_graph
from domain.service import RagService
from tests.conftest import FakeGenerator, FakeGrader, FakeRetriever, FakeWebSearch, make_chunk


class FakeClock:
    def __init__(self, stamps: list[float]) -> None:
        self._stamps = iter(stamps)

    def __call__(self) -> float:
        return next(self._stamps)


def _refusing_graph():
    return build_rag_graph(
        GraphDeps(
            retriever=FakeRetriever([make_chunk()]),
            grader=FakeGrader(relevance=0.0),
            web_searcher=FakeWebSearch(),
            generator=FakeGenerator(),
        )
    )


def test_latency_is_measured_with_the_injected_clock() -> None:
    service = RagService(_refusing_graph(), clock=FakeClock([10.0, 10.25]))
    answer = service.answer("unknown topic")
    assert answer.latency_ms == 250
    assert answer.route_taken == "refused"


def test_answer_shape_matches_the_public_contract() -> None:
    service = RagService(_refusing_graph(), clock=FakeClock([0.0, 0.001]))
    answer = service.answer("unknown topic")
    payload = answer.model_dump()
    assert set(payload) == {"answer", "citations", "route_taken", "confidence", "latency_ms"}
    assert isinstance(payload["answer"], str)
    assert isinstance(payload["citations"], list)
    assert payload["route_taken"] in {"local", "web_fallback", "refused"}
    assert 0.0 <= payload["confidence"] <= 1.0
    assert isinstance(payload["latency_ms"], int)


def test_blank_question_is_rejected() -> None:
    service = RagService(_refusing_graph())
    with pytest.raises(ValueError):
        service.answer("   ")


def test_missing_state_fields_fall_back_to_refusal_defaults() -> None:
    class EmptyGraph:
        def invoke(self, input):
            return {}

    answer = RagService(EmptyGraph()).answer("q")
    assert answer.route_taken == "refused"
    assert answer.citations == []
    assert answer.confidence == 0.0
