from __future__ import annotations

import pytest

from domain.errors import WebSearchError
from domain.generation import AnswerGenerator
from domain.graph import REFUSAL_ANSWER, GraphDeps, build_rag_graph
from infra.llm import Completion
from tests.conftest import (
    FakeGenerator,
    FakeGrader,
    FakeRetriever,
    FakeWebSearch,
    make_chunk,
)


def _graph(
    *,
    chunks=None,
    relevance: float = 0.9,
    by_id: dict[str, float] | None = None,
    web=None,
    web_error: Exception | None = None,
    threshold: float = 0.5,
    top_k: int = 6,
):
    retriever = FakeRetriever(chunks or [make_chunk()])
    grader = FakeGrader(relevance=relevance, by_id=by_id)
    web_search = FakeWebSearch(web, error=web_error)
    generator = FakeGenerator()
    graph = build_rag_graph(
        GraphDeps(
            retriever=retriever,
            grader=grader,
            web_searcher=web_search,
            generator=generator,
            top_k=top_k,
            relevance_threshold=threshold,
        )
    )
    return graph, retriever, grader, web_search, generator


def test_local_route_answers_from_relevant_local_chunks() -> None:
    graph, retriever, grader, web, generator = _graph(relevance=0.9)

    state = graph.invoke({"question": "how do pools work?"})

    assert state["route"] == "local"
    assert retriever.queries == ["how do pools work?"]
    assert grader.calls[0][0] == "how do pools work?"
    assert web.calls == []  # no fallback when local relevance is sufficient
    assert len(generator.calls) == 1
    assert state["citations"]


def test_web_fallback_when_local_relevance_below_threshold() -> None:
    web_chunk = make_chunk("web-1", "web answer", source="https://example.com/doc")
    graph, _, _, web, generator = _graph(relevance=0.2, web=[web_chunk])

    state = graph.invoke({"question": "unseen topic"})

    assert state["route"] == "web_fallback"
    assert web.calls == ["unseen topic"]
    assert [c.chunk_id for c in generator.calls[0][1]] == ["web-1"]
    assert state["citations"][0].source == "https://example.com/doc"


def test_refusal_when_local_and_web_both_miss() -> None:
    graph, _, _, web, generator = _graph(relevance=0.1, web=[])

    state = graph.invoke({"question": "totally unknown"})

    assert state["route"] == "refused"
    assert state["answer"] == REFUSAL_ANSWER
    assert state["citations"] == []
    assert state["confidence"] == 0.0
    assert web.calls == ["totally unknown"]
    assert generator.calls == []  # no generation on refusal


def test_web_search_error_becomes_refusal_not_crash() -> None:
    graph, _, _, _, generator = _graph(relevance=0.1, web_error=WebSearchError("search is down"))

    state = graph.invoke({"question": "q"})

    assert state["route"] == "refused"
    assert state["notes"] == ["web search failed; refusing instead of guessing"]
    assert generator.calls == []


class ScriptedLLM:
    def __init__(self, text: str) -> None:
        self.text = text

    def complete(self, *, system: str, user: str) -> Completion:
        return Completion(text=self.text)


def test_citation_of_retrieved_but_unselected_chunk_is_allowed() -> None:
    chunks = [make_chunk("low"), make_chunk("high")]
    llm = ScriptedLLM('{"answer": "a", "citations": ["low"], "confidence": 0.5}')
    graph = build_rag_graph(
        GraphDeps(
            retriever=FakeRetriever(chunks),
            grader=FakeGrader(by_id={"low": 0.2, "high": 0.8}),
            web_searcher=FakeWebSearch(),
            generator=AnswerGenerator(llm),
            relevance_threshold=0.5,
        )
    )

    state = graph.invoke({"question": "q"})

    assert state["route"] == "local"
    assert [citation.chunk_id for citation in state["citations"]] == ["low"]


def test_threshold_is_inclusive_at_the_boundary() -> None:
    at_threshold, _, _, _, _ = _graph(relevance=0.5, threshold=0.5)
    just_below, _, _, _, _ = _graph(relevance=0.499, threshold=0.5, web=[make_chunk("w")])

    assert at_threshold.invoke({"question": "q"})["route"] == "local"
    assert just_below.invoke({"question": "q"})["route"] == "web_fallback"


def test_only_chunks_at_or_above_threshold_are_selected() -> None:
    chunks = [make_chunk("low"), make_chunk("high")]
    graph, _, _, _, generator = _graph(
        chunks=chunks, by_id={"low": 0.2, "high": 0.8}, threshold=0.5
    )

    graph.invoke({"question": "q"})

    assert [c.chunk_id for c in generator.calls[0][1]] == ["high"]


def test_top_k_is_applied_before_grading() -> None:
    chunks = [make_chunk(f"c{i}") for i in range(5)]
    graph, _, grader, _, _ = _graph(chunks=chunks, top_k=2)

    graph.invoke({"question": "q"})

    assert len(grader.calls[0][1]) == 2


def test_graph_deps_reject_invalid_configuration() -> None:
    base = {
        "retriever": FakeRetriever([]),
        "grader": FakeGrader(),
        "web_searcher": FakeWebSearch(),
        "generator": FakeGenerator(),
    }
    with pytest.raises(ValueError):
        GraphDeps(**base, top_k=0)
    with pytest.raises(ValueError):
        GraphDeps(**base, relevance_threshold=1.5)
