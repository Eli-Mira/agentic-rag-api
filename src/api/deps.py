"""FastAPI dependencies backed by app state."""

from __future__ import annotations

from fastapi import Request

from domain.errors import ServiceUnavailableError
from domain.ingestion import IngestionService
from domain.service import RagService


def get_service(request: Request) -> RagService:
    service = getattr(request.app.state, "service", None)
    if service is None:
        raise ServiceUnavailableError("service not ready")
    return service


def get_ingestion_service(request: Request) -> IngestionService:
    service = getattr(request.app.state, "ingestion_service", None)
    if service is None:
        raise ServiceUnavailableError("ingestion not ready")
    return service
