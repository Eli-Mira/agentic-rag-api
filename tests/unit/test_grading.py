from __future__ import annotations

import pytest

from domain.errors import LLMOutputError
from domain.grading import RelevanceGrader
from infra.llm import Completion, StubLLM
from tests.conftest import make_chunk


class ScriptedLLM:
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls: list[tuple[str, str]] = []

    def complete(self, *, system: str, user: str) -> Completion:
        self.calls.append((system, user))
        return Completion(text=self.text)


def test_stub_grader_scores_matching_chunks_higher() -> None:
    grader = RelevanceGrader(StubLLM())
    chunks = [
        make_chunk("c1", "Token bucket rate limiting rejects excess requests."),
        make_chunk("c2", "Kubernetes schedules pods onto nodes."),
    ]

    graded = grader.grade("How does token bucket rate limiting work?", chunks)

    by_id = {item.chunk.chunk_id: item.relevance for item in graded}
    assert by_id["c1"] > by_id["c2"]
    assert 0.0 <= by_id["c2"] <= 1.0


def test_grade_with_no_chunks_skips_the_llm() -> None:
    llm = ScriptedLLM("unused")
    assert RelevanceGrader(llm).grade("q", []) == []
    assert llm.calls == []


def test_unknown_chunk_id_is_rejected() -> None:
    llm = ScriptedLLM('{"grades": [{"chunk_id": "ghost", "relevance": 0.9}]}')
    with pytest.raises(LLMOutputError):
        RelevanceGrader(llm).grade("q", [make_chunk("c1")])


def test_duplicate_grades_are_rejected() -> None:
    llm = ScriptedLLM(
        '{"grades": [{"chunk_id": "c1", "relevance": 0.9}, {"chunk_id": "c1", "relevance": 0.1}]}'
    )
    with pytest.raises(LLMOutputError):
        RelevanceGrader(llm).grade("q", [make_chunk("c1")])


def test_malformed_json_is_rejected() -> None:
    with pytest.raises(LLMOutputError):
        RelevanceGrader(ScriptedLLM("I think it is relevant.")).grade("q", [make_chunk("c1")])


def test_out_of_range_relevance_is_rejected() -> None:
    llm = ScriptedLLM('{"grades": [{"chunk_id": "c1", "relevance": 1.5}]}')
    with pytest.raises(LLMOutputError):
        RelevanceGrader(llm).grade("q", [make_chunk("c1")])


def test_missing_grade_defaults_to_zero() -> None:
    llm = ScriptedLLM('{"grades": [{"chunk_id": "c1", "relevance": 0.8}]}')
    graded = RelevanceGrader(llm).grade("q", [make_chunk("c1"), make_chunk("c2")])
    by_id = {item.chunk.chunk_id: item for item in graded}
    assert by_id["c1"].relevance == pytest.approx(0.8)
    assert by_id["c2"].relevance == 0.0
    assert by_id["c2"].reason == "not graded"
