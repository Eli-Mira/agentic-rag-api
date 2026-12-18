"""Pydantic models shared across the domain, API and evaluation layers."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

RouteTaken = Literal["local", "web_fallback", "refused"]


class ScoredChunk(BaseModel):
    """A retrieved chunk with a retrieval score."""

    model_config = {"frozen": True}

    chunk_id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    content: str = Field(min_length=1)
    score: float = 0.0


class GradedChunk(BaseModel):
    """A chunk plus the LLM grader's relevance judgement."""

    model_config = {"frozen": True}

    chunk: ScoredChunk
    relevance: float = Field(ge=0.0, le=1.0)
    reason: str = ""


class Citation(BaseModel):
    """A citation the API returns; always backed by a chunk that was retrieved."""

    model_config = {"frozen": True}

    chunk_id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    snippet: str = Field(min_length=1)


class GeneratedAnswer(BaseModel):
    """Validated output of the answer generator."""

    model_config = {"frozen": True}

    answer: str = Field(min_length=1)
    citations: list[Citation] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)


class RagAnswer(BaseModel):
    """The public API output contract."""

    model_config = {"frozen": True}

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    route_taken: RouteTaken
    confidence: float = Field(ge=0.0, le=1.0)
    latency_ms: int = Field(ge=0)


class IngestResult(BaseModel):
    """Outcome of one ingestion batch."""

    model_config = {"frozen": True}

    inserted: int = Field(ge=0)
    duplicates: int = Field(ge=0)
