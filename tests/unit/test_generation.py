from __future__ import annotations

import pytest

from domain.errors import CitationValidationError, LLMOutputError
from domain.generation import AnswerGenerator
from infra.llm import Completion
from tests.conftest import make_chunk


class ScriptedLLM:
    def __init__(self, text: str) -> None:
        self.text = text

    def complete(self, *, system: str, user: str) -> Completion:
        return Completion(text=self.text)


def test_valid_citation_is_mapped_to_source_and_snippet() -> None:
    llm = ScriptedLLM('{"answer": "Use RRF.", "citations": ["c1"], "confidence": 0.7}')
    generated = AnswerGenerator(llm).generate("q", [make_chunk("c1", source="docs/rrf.md")])

    assert generated.answer == "Use RRF."
    assert generated.confidence == pytest.approx(0.7)
    assert [citation.source for citation in generated.citations] == ["docs/rrf.md"]
    assert generated.citations[0].chunk_id == "c1"


def test_duplicate_citations_are_deduplicated_in_order() -> None:
    llm = ScriptedLLM('{"answer": "a", "citations": ["c2", "c1", "c2"], "confidence": 0.5}')
    generated = AnswerGenerator(llm).generate("q", [make_chunk("c1"), make_chunk("c2")])
    assert [c.chunk_id for c in generated.citations] == ["c2", "c1"]


def test_citation_of_unretrieved_chunk_is_rejected() -> None:
    llm = ScriptedLLM('{"answer": "a", "citations": ["ghost"], "confidence": 0.5}')
    with pytest.raises(CitationValidationError):
        AnswerGenerator(llm).generate("q", [make_chunk("c1")])


def test_citation_of_retrieved_but_unselected_chunk_is_accepted() -> None:
    llm = ScriptedLLM('{"answer": "a", "citations": ["c2"], "confidence": 0.5}')
    generated = AnswerGenerator(llm).generate(
        "q",
        [make_chunk("c1")],
        retrieved=[make_chunk("c1"), make_chunk("c2", source="docs/c2.md")],
    )
    assert [citation.chunk_id for citation in generated.citations] == ["c2"]
    assert generated.citations[0].source == "docs/c2.md"


def test_citation_outside_the_retrieved_set_is_still_rejected() -> None:
    llm = ScriptedLLM('{"answer": "a", "citations": ["ghost"], "confidence": 0.5}')
    with pytest.raises(CitationValidationError):
        AnswerGenerator(llm).generate("q", [make_chunk("c1")], retrieved=[make_chunk("c1")])


def test_malformed_output_is_rejected() -> None:
    with pytest.raises(LLMOutputError):
        AnswerGenerator(ScriptedLLM("no json here")).generate("q", [make_chunk("c1")])


def test_confidence_out_of_range_is_rejected() -> None:
    llm = ScriptedLLM('{"answer": "a", "citations": [], "confidence": 2.0}')
    with pytest.raises(LLMOutputError):
        AnswerGenerator(llm).generate("q", [make_chunk("c1")])


def test_generate_without_chunks_is_a_programming_error() -> None:
    with pytest.raises(ValueError):
        AnswerGenerator(ScriptedLLM("{}")).generate("q", [])
