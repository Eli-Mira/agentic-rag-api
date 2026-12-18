"""LLM relevance grading with strict validation at the boundary."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import ValidationError

from domain.errors import LLMOutputError
from domain.llm_output import GradeResponse
from domain.models import GradedChunk, ScoredChunk
from domain.parsing import extract_json_object
from domain.prompts import GRADE_SYSTEM, build_grade_prompt
from infra.llm import LLMClient


class RelevanceGrader:
    """Grades retrieved chunks; rejects ids that were never retrieved."""

    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm

    def grade(self, question: str, chunks: Sequence[ScoredChunk]) -> list[GradedChunk]:
        if not chunks:
            return []

        completion = self._llm.complete(
            system=GRADE_SYSTEM, user=build_grade_prompt(question, chunks)
        )
        try:
            parsed = GradeResponse.model_validate_json(extract_json_object(completion.text))
        except (ValueError, ValidationError) as exc:
            raise LLMOutputError("grader returned invalid structured output") from exc

        known = {chunk.chunk_id for chunk in chunks}
        seen: set[str] = set()
        for item in parsed.grades:
            if item.chunk_id not in known:
                raise LLMOutputError("grader referenced a chunk id that was not retrieved")
            if item.chunk_id in seen:
                raise LLMOutputError("grader returned duplicate grades for one chunk")
            seen.add(item.chunk_id)

        missing = known - seen
        if missing:
            raise LLMOutputError("grader did not grade every retrieved chunk")

        by_id = {item.chunk_id: item for item in parsed.grades}
        return [
            GradedChunk(
                chunk=chunk,
                relevance=by_id[chunk.chunk_id].relevance,
                reason=by_id[chunk.chunk_id].reason,
            )
            for chunk in chunks
        ]
