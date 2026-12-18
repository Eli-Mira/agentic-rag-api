"""Evaluation harness for the RAG pipeline.

Modes
-----
stub : deterministic embeddings + deterministic stub LLM + stub web search.
       No network, no API keys. Numbers validate the harness, not a model.
real : OpenAI-compatible embeddings and chat completions, configured through
       the same environment variables the API uses.

Usage
-----
    python -m evals.run_eval --mode stub --output results/stub-baseline.json
    python -m evals.run_eval --mode real
"""

from __future__ import annotations

import argparse
import itertools
import json
import platform
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

if __package__ in (None, ""):  # allow `python evals/run_eval.py`
    _ROOT_DIR = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(_ROOT_DIR), str(_ROOT_DIR / "src")]

from pydantic import BaseModel, Field, model_validator

from domain.errors import RagError
from domain.generation import AnswerGenerator
from domain.grading import RelevanceGrader
from domain.graph import GraphDeps, build_rag_graph
from domain.ingestion import IngestionService
from domain.models import RouteTaken
from domain.service import RagService
from evals.metrics import (
    citation_precision,
    cost_per_1000_queries,
    mean,
    percentile,
    refusal_accuracy,
    route_accuracy,
)
from infra.config import Settings
from infra.embeddings import (
    DeterministicEmbeddingClient,
    EmbeddingClient,
    OpenAIEmbeddingClient,
)
from infra.llm import LLMClient, OpenAICompatibleLLM, StubLLM
from infra.repository import InMemoryRepository
from infra.retrieval import HybridRetriever
from infra.web_search import StubWebSearch

Mode = Literal["stub", "real"]
CaseKind = Literal["local", "web_fallback", "unanswerable"]

_ROOT = Path(__file__).resolve().parents[1]
_STUB_STEP_SECONDS = 0.001


def _stub_clock() -> Callable[[], float]:
    """Synthetic clock for stub mode: one fixed millisecond per reading.

    Stub latency is pure Python overhead with no model calls, so wall-clock
    readings vary run to run and can never be reproduced from a committed
    baseline. A fixed step keeps the report deterministic; the value is a
    placeholder, not a measurement (``--mode real`` uses the wall clock).
    """
    ticks = itertools.count()
    return lambda: next(ticks) * _STUB_STEP_SECONDS


_DEFAULT_DATASET = _ROOT / "evals" / "dataset.jsonl"
_DEFAULT_CORPUS = _ROOT / "evals" / "corpus.jsonl"
_DEFAULT_WEB_INDEX = _ROOT / "evals" / "web_index.jsonl"


class EvalCase(BaseModel):
    model_config = {"extra": "forbid"}

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    kind: CaseKind
    expected_route: RouteTaken
    expected_sources: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _route_matches_kind(self) -> EvalCase:
        expected = {
            "local": "local",
            "web_fallback": "web_fallback",
            "unanswerable": "refused",
        }[self.kind]
        if self.expected_route != expected:
            raise ValueError(f"kind {self.kind!r} requires expected_route {expected!r}")
        if self.kind != "unanswerable" and not self.expected_sources:
            raise ValueError("answerable cases must declare expected_sources")
        return self


class CorpusDoc(BaseModel):
    model_config = {"extra": "forbid"}

    source: str = Field(min_length=1)
    content: str = Field(min_length=1)


class CaseResult(BaseModel):
    case_id: str
    kind: CaseKind
    expected_route: str
    actual_route: str
    expected_sources: list[str]
    cited_sources: list[str]
    latency_ms: int = Field(ge=0)
    cost_usd: float = Field(ge=0)
    error: str | None = None


def load_jsonl(path: Path, model: type[BaseModel]) -> list[BaseModel]:
    rows: list[BaseModel] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(model.model_validate_json(line))
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
    return rows


def load_cases(path: Path = _DEFAULT_DATASET) -> list[EvalCase]:
    return [EvalCase.model_validate(row.model_dump()) for row in load_jsonl(path, EvalCase)]


def build_clients(mode: Mode, settings: Settings) -> tuple[EmbeddingClient, LLMClient]:
    if mode == "stub":
        return (
            DeterministicEmbeddingClient(dimensions=settings.embedding_dimensions),
            StubLLM(),
        )
    if settings.openai_api_key is None:
        raise SystemExit(
            "--mode real requires OPENAI_API_KEY (and optionally OPENAI_BASE_URL / models)"
        )
    api_key = settings.openai_api_key.get_secret_value()
    embedder = OpenAIEmbeddingClient(
        base_url=settings.openai_base_url,
        api_key=api_key,
        model=settings.embedding_model,
        dimensions=settings.embedding_dimensions,
        timeout_seconds=settings.llm_timeout_seconds,
    )
    llm = OpenAICompatibleLLM(
        base_url=settings.openai_base_url,
        api_key=api_key,
        model=settings.llm_model,
        timeout_seconds=settings.llm_timeout_seconds,
        input_price_per_1m=settings.llm_input_price_per_1m,
        output_price_per_1m=settings.llm_output_price_per_1m,
    )
    return embedder, llm


def build_service(
    mode: Mode,
    settings: Settings,
    corpus: list[CorpusDoc],
    web_index: list[CorpusDoc],
) -> tuple[RagService, LLMClient]:
    embedder, llm = build_clients(mode, settings)
    repository = InMemoryRepository()
    ingestion = IngestionService(repository, embedder)
    for document in corpus:
        ingestion.ingest(document.source, [document.content])

    web_searcher = StubWebSearch([(doc.source, doc.content) for doc in web_index])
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
    clock = _stub_clock() if mode == "stub" else time.perf_counter
    return RagService(graph, clock=clock), llm


def run_cases(service: RagService, llm: LLMClient, cases: list[EvalCase]) -> list[CaseResult]:
    results: list[CaseResult] = []
    for case in cases:
        spent_before = float(getattr(llm, "spent_usd", 0.0))
        started = time.perf_counter()
        error: str | None = None
        try:
            answer = service.answer(case.question)
            actual_route: str = answer.route_taken
            cited_sources = [citation.source for citation in answer.citations]
            latency_ms = answer.latency_ms
        except RagError as exc:
            actual_route = "error"
            cited_sources = []
            latency_ms = max(0, round((time.perf_counter() - started) * 1000))
            error = type(exc).__name__
        spent_after = float(getattr(llm, "spent_usd", 0.0))
        results.append(
            CaseResult(
                case_id=case.id,
                kind=case.kind,
                expected_route=case.expected_route,
                actual_route=actual_route,
                expected_sources=case.expected_sources,
                cited_sources=cited_sources,
                latency_ms=latency_ms,
                cost_usd=max(0.0, spent_after - spent_before),
                error=error,
            )
        )
    return results


def summarize(results: list[CaseResult], mode: Mode, settings: Settings) -> dict[str, object]:
    latencies = [float(result.latency_ms) for result in results]
    costs = [result.cost_usd for result in results]

    prices_configured = settings.llm_input_price_per_1m > 0 or settings.llm_output_price_per_1m > 0
    if mode == "stub":
        cost: float | None = 0.0
        cost_note = "stub mode makes no paid API calls, so cost is exactly $0"
    elif prices_configured:
        cost = cost_per_1000_queries(mean(costs))
        cost_note = "derived from configured per-1M-token prices and reported usage"
    else:
        cost = None
        cost_note = "set LLM_INPUT_PRICE_PER_1M / LLM_OUTPUT_PRICE_PER_1M to compute cost"

    return {
        "mode": mode,
        "label": (
            "Deterministic stub (lexical heuristic LLM, hashed embeddings): "
            "validates the harness, not model quality."
            if mode == "stub"
            else "Real OpenAI-compatible endpoint; check model and prices in the environment."
        ),
        "cases": len(results),
        "metrics": {
            "citation_precision": round(citation_precision(results), 4),
            "refusal_accuracy": round(refusal_accuracy(results), 4),
            "route_accuracy": round(route_accuracy(results), 4),
            "p95_latency_ms": round(percentile(latencies, 95), 3),
            "mean_latency_ms": round(mean(latencies), 3),
            "cost_per_1000_queries_usd": None if cost is None else round(cost, 6),
        },
        "cost_note": cost_note,
        "latency_note": (
            "stub mode uses a fixed synthetic clock (1 ms per query); "
            "latency is a placeholder, not a measurement"
            if mode == "stub"
            else "wall-clock time around the graph invocation"
        ),
        "failures": [
            {
                "id": result.case_id,
                "expected_route": result.expected_route,
                "actual_route": result.actual_route,
                "error": result.error,
            }
            for result in results
            if result.actual_route != result.expected_route
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the RAG evaluation harness.")
    parser.add_argument("--mode", choices=("stub", "real"), default="stub")
    parser.add_argument("--dataset", type=Path, default=_DEFAULT_DATASET)
    parser.add_argument("--corpus", type=Path, default=_DEFAULT_CORPUS)
    parser.add_argument("--web-index", type=Path, default=_DEFAULT_WEB_INDEX)
    parser.add_argument("--output", type=Path, default=None, help="write the report here")
    args = parser.parse_args(argv)

    settings = Settings()
    cases = load_cases(args.dataset)
    corpus = [
        CorpusDoc.model_validate(row.model_dump()) for row in load_jsonl(args.corpus, CorpusDoc)
    ]
    web_index = [
        CorpusDoc.model_validate(row.model_dump()) for row in load_jsonl(args.web_index, CorpusDoc)
    ]

    service, llm = build_service(args.mode, settings, corpus, web_index)
    results = run_cases(service, llm, cases)
    report = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "dataset": str(args.dataset.relative_to(_ROOT))
        if args.dataset.is_relative_to(_ROOT)
        else str(args.dataset),
        **summarize(results, args.mode, settings),
    }

    text = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
        print(f"wrote {args.output}")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
