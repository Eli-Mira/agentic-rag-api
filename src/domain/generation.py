"""Answer generation with citation validation."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import ValidationError

from domain.errors import CitationValidationError, LLMOutputError
from domain.llm_output import AnswerResponse
from domain.models import Citation, GeneratedAnswer, ScoredChunk
from domain.parsing import extract_json_object
from domain.prompts import ANSWER_SYSTEM, build_answer_prompt
from domain.text import truncate
from infra.llm import LLMClient

_SNIPPET_CHARS = 240


class AnswerGenerator:
    """Turns graded chunks into an answer whose citations are provably grounded."""

    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm

    def generate(
        self,
        question: str,
        chunks: Sequence[ScoredChunk],
        *,
        retrieved: Sequence[ScoredChunk] | None = None,
    ) -> GeneratedAnswer:
        if not chunks:
            raise ValueError("cannot generate an answer without source chunks")

        completion = self._llm.complete(
            system=ANSWER_SYSTEM, user=build_answer_prompt(question, chunks)
        )
        try:
            parsed = AnswerResponse.model_validate_json(extract_json_object(completion.text))
        except (ValueError, ValidationError) as exc:
            raise LLMOutputError("answerer returned invalid structured output") from exc

        by_id = {chunk.chunk_id: chunk for chunk in (chunks if retrieved is None else retrieved)}
        unknown = sorted(set(parsed.citations) - by_id.keys())
        if unknown:
            raise CitationValidationError("answer cited a chunk id that was not retrieved")

        citations = [
            Citation(
                chunk_id=chunk_id,
                source=by_id[chunk_id].source,
                snippet=truncate(by_id[chunk_id].content, _SNIPPET_CHARS),
            )
            for chunk_id in dict.fromkeys(parsed.citations)
        ]
        return GeneratedAnswer(
            answer=parsed.answer,
            citations=citations,
            confidence=parsed.confidence,
        )
