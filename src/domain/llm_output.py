"""Pydantic models for the JSON the LLM is asked to return."""

from __future__ import annotations

from pydantic import BaseModel, Field


class GradeItem(BaseModel):
    chunk_id: str = Field(min_length=1)
    relevance: float = Field(ge=0.0, le=1.0)
    reason: str = ""


class GradeResponse(BaseModel):
    grades: list[GradeItem] = Field(min_length=1)


class AnswerResponse(BaseModel):
    answer: str = Field(min_length=1)
    citations: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
