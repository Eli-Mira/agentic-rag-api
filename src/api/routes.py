"""HTTP routes."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, status

from api.deps import get_ingestion_service, get_service
from api.schemas import (
    ErrorResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from domain.ingestion import IngestionService
from domain.service import RagService

router = APIRouter()

_ERROR_RESPONSES = {
    502: {"model": ErrorResponse, "description": "LLM or structured-output failure"},
    503: {"model": ErrorResponse, "description": "Dependency unavailable"},
    504: {"model": ErrorResponse, "description": "LLM timeout"},
}


@router.get("/healthz", tags=["ops"])
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@router.post(
    "/v1/query",
    response_model=QueryResponse,
    responses=_ERROR_RESPONSES,
    tags=["rag"],
)
def query(
    payload: QueryRequest,
    service: Annotated[RagService, Depends(get_service)],
) -> QueryResponse:
    return service.answer(payload.question)


@router.post(
    "/v1/documents",
    response_model=IngestResponse,
    status_code=status.HTTP_201_CREATED,
    responses={503: {"model": ErrorResponse, "description": "Dependency unavailable"}},
    tags=["documents"],
)
def ingest_document(
    payload: IngestRequest,
    service: Annotated[IngestionService, Depends(get_ingestion_service)],
) -> IngestResponse:
    return service.ingest(payload.source, payload.chunks)
