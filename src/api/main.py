"""FastAPI application factory and runtime wiring."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from api.routes import router
from api.schemas import ErrorDetail, ErrorResponse
from domain.errors import (
    CitationValidationError,
    EmbeddingError,
    LLMError,
    LLMOutputError,
    LLMTimeoutError,
    RetrievalError,
    ServiceUnavailableError,
    WebSearchError,
)
from domain.generation import AnswerGenerator
from domain.grading import RelevanceGrader
from domain.graph import GraphDeps, build_rag_graph
from domain.ingestion import IngestionService
from domain.service import RagService
from infra.config import Settings, get_settings
from infra.embeddings import (
    DeterministicEmbeddingClient,
    EmbeddingClient,
    OpenAIEmbeddingClient,
)
from infra.llm import LLMClient, OpenAICompatibleLLM, StubLLM
from infra.pgvector_repository import PgVectorRepository
from infra.repository import InMemoryRepository, Repository
from infra.retrieval import HybridRetriever
from infra.web_search import HttpWebSearch, StubWebSearch

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Services:
    rag: RagService
    ingestion: IngestionService


def _require_api_key(settings: Settings) -> str:
    if settings.openai_api_key is None:
        raise RuntimeError("OPENAI_API_KEY is required when a provider is set to 'openai'")
    return settings.openai_api_key.get_secret_value()


def _build_embedder(settings: Settings) -> EmbeddingClient:
    if settings.embedding_provider == "openai":
        return OpenAIEmbeddingClient(
            base_url=settings.openai_base_url,
            api_key=_require_api_key(settings),
            model=settings.embedding_model,
            dimensions=settings.embedding_dimensions,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    return DeterministicEmbeddingClient(dimensions=settings.embedding_dimensions)


def _build_llm(settings: Settings) -> LLMClient:
    if settings.llm_provider == "openai":
        return OpenAICompatibleLLM(
            base_url=settings.openai_base_url,
            api_key=_require_api_key(settings),
            model=settings.llm_model,
            timeout_seconds=settings.llm_timeout_seconds,
            input_price_per_1m=settings.llm_input_price_per_1m,
            output_price_per_1m=settings.llm_output_price_per_1m,
        )
    return StubLLM()


def _build_repository(settings: Settings) -> Repository:
    if not settings.database_url:
        return InMemoryRepository()
    repository = PgVectorRepository(settings.database_url, dimensions=settings.embedding_dimensions)
    try:
        repository.ensure_schema()
    except RetrievalError:
        # Serve anyway: /v1/query will answer 503 until the store is reachable.
        logger.warning("document store unavailable at startup; queries will return 503")
    return repository


def build_services(settings: Settings) -> Services:
    embedder = _build_embedder(settings)
    llm = _build_llm(settings)
    repository = _build_repository(settings)
    web_searcher = (
        HttpWebSearch(
            url=settings.web_search_url,
            api_key=(
                settings.web_search_api_key.get_secret_value()
                if settings.web_search_api_key
                else None
            ),
        )
        if settings.web_search_url
        else StubWebSearch([])
    )

    graph = build_rag_graph(
        GraphDeps(
            retriever=HybridRetriever(repository, embedder, top_k=settings.top_k),
            grader=RelevanceGrader(llm),
            web_searcher=web_searcher,
            generator=AnswerGenerator(llm),
            top_k=settings.top_k,
            relevance_threshold=settings.relevance_threshold,
        )
    )
    return Services(
        rag=RagService(graph),
        ingestion=IngestionService(repository, embedder),
    )


def _error_response(status_code: int, code: str, message: str) -> JSONResponse:
    body = ErrorResponse(error=ErrorDetail(code=code, message=message))
    return JSONResponse(status_code=status_code, content=body.model_dump())


def _register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        details = "; ".join(
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in exc.errors()
        )
        return _error_response(
            422, "validation_error", details or "The request body failed validation."
        )

    @app.exception_handler(ServiceUnavailableError)
    async def _service_unavailable(request: Request, exc: ServiceUnavailableError) -> JSONResponse:
        return _error_response(503, "service_unavailable", "The service is not ready.")

    @app.exception_handler(RetrievalError)
    async def _retrieval_unavailable(request: Request, exc: RetrievalError) -> JSONResponse:
        return _error_response(503, "retrieval_unavailable", "The document store is unavailable.")

    @app.exception_handler(EmbeddingError)
    async def _embedding_unavailable(request: Request, exc: EmbeddingError) -> JSONResponse:
        return _error_response(
            503, "embedding_unavailable", "The embedding service is unavailable."
        )

    @app.exception_handler(WebSearchError)
    async def _web_unavailable(request: Request, exc: WebSearchError) -> JSONResponse:
        return _error_response(
            503, "web_search_unavailable", "The web search service is unavailable."
        )

    @app.exception_handler(LLMTimeoutError)
    async def _llm_timeout(request: Request, exc: LLMTimeoutError) -> JSONResponse:
        return _error_response(504, "llm_timeout", "The language model did not respond in time.")

    @app.exception_handler(CitationValidationError)
    async def _citation_invalid(request: Request, exc: CitationValidationError) -> JSONResponse:
        return _error_response(
            502,
            "citation_validation_failed",
            "The language model cited a source that was not retrieved.",
        )

    @app.exception_handler(LLMOutputError)
    async def _llm_invalid_output(request: Request, exc: LLMOutputError) -> JSONResponse:
        return _error_response(
            502, "llm_invalid_output", "The language model returned invalid structured output."
        )

    @app.exception_handler(LLMError)
    async def _llm_error(request: Request, exc: LLMError) -> JSONResponse:
        return _error_response(502, "llm_error", "The language model request failed.")


def create_app(settings: Settings | None = None, *, services: Services | None = None) -> FastAPI:
    """Build the app. Tests pass fake ``services`` to avoid any external I/O."""
    resolved = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if app.state.services is None:
            app.state.services = build_services(app.state.settings)
        app.state.service = app.state.services.rag
        app.state.ingestion_service = app.state.services.ingestion
        yield

    app = FastAPI(title=resolved.app_name, version=resolved.app_version, lifespan=lifespan)
    app.state.settings = resolved
    app.state.services = services
    app.state.service = None
    app.state.ingestion_service = None

    app.include_router(router)
    _register_error_handlers(app)
    return app


app = create_app()
