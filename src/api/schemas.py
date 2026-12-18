"""Strict request/response models for the HTTP API."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from domain.models import IngestResult, RagAnswer

# The public answer contract lives in the domain; the API re-exports it so the
# OpenAPI schema and the graph output can never drift apart.
QueryResponse = RagAnswer
IngestResponse = IngestResult


class QueryRequest(BaseModel):
    model_config = {"extra": "forbid"}

    question: str = Field(min_length=1, max_length=2000)

    @field_validator("question")
    @classmethod
    def _question_not_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("question must not be blank")
        return stripped


class IngestRequest(BaseModel):
    model_config = {"extra": "forbid"}

    source: str = Field(min_length=1, max_length=500)
    chunks: list[str] = Field(min_length=1, max_length=128)

    @field_validator("source")
    @classmethod
    def _source_not_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("source must not be blank")
        return stripped

    @field_validator("chunks")
    @classmethod
    def _chunks_not_blank(cls, value: list[str]) -> list[str]:
        cleaned = [chunk.strip() for chunk in value]
        if any(not chunk for chunk in cleaned):
            raise ValueError("chunks must not be blank")
        return cleaned


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail
