"""The four-node LangGraph state machine: retrieve -> grade -> fallback -> generate.

Routing rules:
- best graded relevance >= threshold  -> answer from local chunks
- otherwise web search                 -> answer from web chunks when non-empty
- otherwise                           -> explicit refusal (no generation call)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from domain.errors import WebSearchError
from domain.models import Citation, GradedChunk, RouteTaken, ScoredChunk
from domain.ports import Generator, Grader, Retriever, WebSearcher

REFUSAL_ANSWER = (
    "I could not find enough relevant information in the indexed documents or the "
    "web search results to answer this question."
)


class RagState(TypedDict, total=False):
    question: str
    local_chunks: list[ScoredChunk]
    graded_chunks: list[GradedChunk]
    selected_chunks: list[ScoredChunk]
    web_chunks: list[ScoredChunk]
    route: RouteTaken
    answer: str
    citations: list[Citation]
    confidence: float
    notes: list[str]


@dataclass(frozen=True)
class GraphDeps:
    retriever: Retriever
    grader: Grader
    web_searcher: WebSearcher
    generator: Generator
    top_k: int = 6
    relevance_threshold: float = 0.5

    def __post_init__(self) -> None:
        if self.top_k < 1:
            raise ValueError("top_k must be >= 1")
        if not 0.0 <= self.relevance_threshold <= 1.0:
            raise ValueError("relevance_threshold must be within [0, 1]")


def _retrieve_node(deps: GraphDeps):
    def node(state: RagState) -> dict[str, Any]:
        chunks = deps.retriever.retrieve(state["question"])[: deps.top_k]
        return {"local_chunks": chunks}

    return node


def _grade_node(deps: GraphDeps):
    def node(state: RagState) -> dict[str, Any]:
        graded = deps.grader.grade(state["question"], state.get("local_chunks", []))
        return {"graded_chunks": graded}

    return node


def _fallback_node(deps: GraphDeps):
    def node(state: RagState) -> dict[str, Any]:
        graded = state.get("graded_chunks", [])
        best = max((item.relevance for item in graded), default=0.0)
        if best >= deps.relevance_threshold:
            selected = [item.chunk for item in graded if item.relevance >= deps.relevance_threshold]
            return {"route": "local", "selected_chunks": selected}

        notes: list[str] = []
        try:
            web_chunks = deps.web_searcher.search(state["question"])
        except WebSearchError:
            web_chunks = []
            notes.append("web search failed; refusing instead of guessing")
        if web_chunks:
            return {
                "route": "web_fallback",
                "web_chunks": web_chunks,
                "selected_chunks": web_chunks,
                "notes": notes,
            }
        return {
            "route": "refused",
            "selected_chunks": [],
            "answer": REFUSAL_ANSWER,
            "citations": [],
            "confidence": 0.0,
            "notes": notes,
        }

    return node


def _generate_node(deps: GraphDeps):
    def node(state: RagState) -> dict[str, Any]:
        selected = state.get("selected_chunks", [])
        retrieved = selected
        if state.get("route") == "local":
            retrieved = state.get("local_chunks", selected)
        result = deps.generator.generate(state["question"], selected, retrieved=retrieved)
        return {
            "answer": result.answer,
            "citations": result.citations,
            "confidence": result.confidence,
        }

    return node


def route_after_fallback(state: RagState) -> Literal["generate", "refused"]:
    return "generate" if state.get("route") in ("local", "web_fallback") else "refused"


def build_rag_graph(deps: GraphDeps):
    """Compile the state machine. The compiled graph is stateless per invoke."""
    graph = StateGraph(RagState)
    graph.add_node("retrieve", _retrieve_node(deps))
    graph.add_node("grade", _grade_node(deps))
    graph.add_node("fallback", _fallback_node(deps))
    graph.add_node("generate", _generate_node(deps))

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_edge("grade", "fallback")
    graph.add_conditional_edges(
        "fallback",
        route_after_fallback,
        {"generate": "generate", "refused": END},
    )
    graph.add_edge("generate", END)
    return graph.compile()
