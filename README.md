# Agentic RAG API

An evaluated retrieval-augmented generation service that decides whether it can answer before it answers: hybrid search, an LLM relevance grader, web fallback and explicit refusal.

[![CI](https://github.com/Eli-Mira/agentic-rag-api/actions/workflows/ci.yml/badge.svg)](https://github.com/Eli-Mira/agentic-rag-api/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)](pyproject.toml)

## Why this exists

Most RAG demos retrieve the nearest chunks and hand them to a model, which means they answer every question, including the ones the index cannot support. On a corpus that has drifted, the nearest chunk is often topically adjacent and useless, and a fluent wrong answer is worse than no answer. This service puts a graded decision between retrieval and generation: answer locally, fall back to the web, or refuse. The evaluation harness scores that decision, not just the prose it produces.

## What it does

- Hybrid retrieval: Postgres full-text ranking and pgvector cosine similarity, fused with Reciprocal Rank Fusion.
- Idempotent ingestion: SHA-256 content hashes with `ON CONFLICT DO NOTHING`, so re-running ingestion does not duplicate chunks.
- Four-node LangGraph state machine: retrieve, grade, fallback, generate.
- LLM grading with strict Pydantic validation; a citation to a chunk that was never retrieved is rejected, not rendered.
- Explicit refusal when both local and web sources miss, with no generator call.
- An LLM boundary with an OpenAI-compatible client and a deterministic offline stub.
- An evaluation harness over 50 labeled cases measuring citation precision, refusal accuracy, p95 latency and cost per 1,000 queries.

## Architecture

```mermaid
flowchart LR
    Q[POST /v1/query] --> R[retrieve<br/>FTS + pgvector<br/>fused with RRF]
    R --> G[grade<br/>LLM relevance per chunk]
    G -->|best relevance >= threshold| A[generate<br/>citations validated]
    G -->|best relevance < threshold| F[fallback<br/>web search]
    F -->|web results| A
    F -->|nothing found| X[refuse<br/>no generator call]
    A --> O[answer, citations, route, confidence, latency]
    X --> O
```

Request path: the router validates the body, the service compiles a question into the graph, and the graph invokes `HybridRetriever` (embed the question, run both rankings in the repository, fuse them with RRF). Every retrieved chunk is graded for relevance in one LLM call. If the best grade clears `RELEVANCE_THRESHOLD`, only the chunks at or above it are passed to the generator. Otherwise the fallback node searches the web; if that returns nothing, the graph refuses and the generator is never called. The service times the whole invocation and returns the contract fields.

The LLM boundary is a protocol (`infra/llm.py`). `OpenAICompatibleLLM` speaks `/chat/completions` to any compatible endpoint; `StubLLM` answers the same prompts with a deterministic lexical heuristic so tests and stub evals need no keys. The grader and generator each parse the model's JSON into Pydantic models before anything downstream sees it.

## Quickstart

From the repository root:

```bash
make install     # creates .venv and installs the package with dev extras
make test        # offline: no Docker, no network, no API keys
make lint
make run         # serves on 0.0.0.0:8000; open http://127.0.0.1:8000
```

Docker (pgvector Postgres + the API):

```bash
cp .env.example .env
docker compose up --build
curl -s localhost:8000/healthz
```

The API starts even if Postgres is unreachable; queries then return a typed `503` instead of crashing the process.

## API

### Ingest

```bash
curl -s -X POST localhost:8000/v1/documents \
  -H 'content-type: application/json' \
  -d '{"source":"docs/rate-limiting.md","chunks":["The public API uses a token bucket rate limiter. Each API key receives 100 requests per minute, the bucket refills continuously, and rejected requests return HTTP 429 with a Retry-After header."]}'
```

```json
{"inserted":1,"duplicates":0}
```

Sending the same chunk again returns `{"inserted":0,"duplicates":1}`.

### Query

```bash
curl -s -X POST localhost:8000/v1/query \
  -H 'content-type: application/json' \
  -d '{"question":"How does the token bucket rate limiter handle an API key that exceeds its request budget?"}'
```

```json
{
  "answer": "The public API uses a token bucket rate limiter.",
  "citations": [
    {
      "chunk_id": "mem-770edd91f41ee4b6",
      "source": "docs/rate-limiting.md",
      "snippet": "The public API uses a token bucket rate limiter. Each API key receives 100 requests per minute, the bucket refills continuously, and rejected requests return HTTP 429 with a Retry-After header."
    }
  ],
  "route_taken": "local",
  "confidence": 0.7,
  "latency_ms": 23
}
```

A question nothing can support returns a refusal instead:

```json
{
  "answer": "I could not find enough relevant information in the indexed documents or the web search results to answer this question.",
  "citations": [],
  "route_taken": "refused",
  "confidence": 0.0,
  "latency_ms": 1
}
```

Both responses above were captured from a local run with the stub providers and the in-memory store; the stub's extractive answer is intentionally plain.

Typed errors always use the same envelope and never include stack traces:

```json
{"error": {"code": "citation_validation_failed", "message": "The language model cited a source that was not retrieved."}}
```

| Status | Code | Cause |
|--------|------|-------|
| 422 | `validation_error` | bad request body: blank question, unknown field, empty chunks |
| 502 | `llm_error`, `llm_invalid_output`, `citation_validation_failed` | model call failed or returned unvalidated output |
| 503 | `retrieval_unavailable`, `embedding_unavailable`, `web_search_unavailable`, `service_unavailable` | dependency unreachable, or the app is not ready |
| 504 | `llm_timeout` | model did not answer within `LLM_TIMEOUT_SECONDS` |

## Design decisions and trade-offs

**Grade before generating (the main trade-off).** The LLM grader adds roughly 400-800 ms to p95 versus raw vector similarity: a design estimate from typical short-prompt chat latency, not a measurement (see [ADR 0001](docs/adr/0001-grader-vs-vector.md)). What it buys is precision on stale documents. Cosine scores are not comparable across queries or embedding models, so a bare score threshold either lets junk through or refuses good answers; a grader judges relevance against the actual question. The cost is one extra model call per query and a new failure surface (malformed grades), which strict validation turns into a typed `502` rather than a bad answer.

**Refusal as a first-class route.** The service would rather return nothing than something unsupported. That is a product choice: it hurts recall on questions the corpus almost answers, and it depends on the threshold being tuned per corpus.

**RRF instead of weighted scores.** Full-text rank and cosine similarity live on different scales. RRF only uses ranks, so there is nothing to calibrate and no learned weights to maintain. The cost is that it discards score magnitude: a perfect vector match and a marginal one contribute the same if they hold the same rank.

**Sync repository, sync routes.** FastAPI runs `def` endpoints in its thread pool, so a blocking psycopg query never blocks the event loop, and the graph stays ordinary synchronous code. The cost is one thread per in-flight query and a connection opened per operation instead of a pool. Add `psycopg_pool` when connection setup shows up in latency.

**Deterministic stubs as a product feature.** `StubLLM` and `DeterministicEmbeddingClient` make the whole pipeline runnable with no keys, which is what keeps 100+ tests offline and the eval reproducible. They are heuristics: the stub is lexical, not semantic, and every stub result is labeled as such. Real-model numbers require `--mode real` and real credentials.

**Content-hash identity.** Deduplication is by SHA-256 of chunk text. Identical chunks from different sources collapse into one row, and an edited chunk gets a new hash, so the old version stays until deleted. That is the price of making ingestion idempotent without a document lifecycle.

## Evaluation / benchmarks

Command (deterministic stub metrics, no network, writes the committed baseline):

```bash
python -m evals.run_eval --mode stub --output results/stub-baseline.json
```

Environment for the numbers below: WSL2, Python 3.13.5, stub LLM + deterministic hashed embeddings, in-memory store, 50 labeled cases (35 local, 10 web-fallback, 5 unanswerable).

| Metric | Value |
|--------|-------|
| Route accuracy | 1.0000 |
| Citation precision | 1.0000 |
| Refusal accuracy | 1.0000 |
| p95 latency | 1.0 ms (synthetic clock) |
| Mean latency | 1.0 ms (synthetic clock) |
| Cost per 1,000 queries | $0.00 |

**These are stub-mode numbers.** The stub is a lexical heuristic and the dataset is curated, so near-perfect routing is a check that the graph, metrics and labels agree, not evidence about a real model. In stub mode latency comes from a fixed synthetic clock (1 ms per query, injected into `RagService`), so the report is reproducible but the figure is a placeholder, not a measurement; `--mode real` uses the wall clock. Cost is exactly zero because no paid API is called. With real credentials, `python -m evals.run_eval --mode real` measures the same metrics against the configured endpoint; fill in `LLM_INPUT_PRICE_PER_1M` and `LLM_OUTPUT_PRICE_PER_1M` to get a cost figure, otherwise the report says cost is unknown instead of inventing one.

Every metric in the committed `results/stub-baseline.json` reproduces exactly from a fresh stub run, and a test keeps the table above in sync with that file. `refusal_accuracy` scores only the refuse-vs-answer decision (a `web_fallback` answer to a `local` case counts as correct there); `route_accuracy` is the metric that scores the exact route. `expected_sources` in the dataset names the intended answer source(s) for a case, not every document that shares vocabulary with the question.

### Limitations

- No real-model evaluation numbers are claimed: the stub table above validates the harness, not model quality. `--mode real` exists but was not run here (no API key).
- The 400-800 ms grader overhead is a design estimate, not a measurement.
- No authentication or rate limiting on the API; deploy it behind a gateway.
- No document update or delete endpoint: stale chunks must be removed in SQL.
- `GET /healthz` is liveness only; it does not check Postgres.
- The in-memory repository resets on restart and is per-process.
- The web adapter is generic (`WEB_SEARCH_URL`); no vendor integration ships.
- SQL repository paths are exercised only by the integration test, which needs Postgres with pgvector.

## Failure modes

| Failure | Detection | Behavior | Recovery |
|---------|-----------|----------|----------|
| Empty index | retrieval returns no chunks; best grade 0 | web fallback, else refusal | ingest documents |
| Stale docs | grader scores the chunk below threshold | fallback or refusal; no answer from stale context | re-ingest and delete the old rows |
| Web outage | `WebSearchError` in the fallback node | refusal with a note; HTTP 200, never a crash | retry when the search service is back |
| LLM timeout | httpx timeout -> `LLMTimeoutError` | `504 llm_timeout`, no partial answer | retry; raise `LLM_TIMEOUT_SECONDS` if the model is consistently slow |
| Malformed LLM output | Pydantic validation -> `LLMOutputError` | `502 llm_invalid_output`; nothing unvalidated reaches the client | retry; inspect the model/prompt |
| Invented citation | cited id not in the retrieved set -> `CitationValidationError` | `502 citation_validation_failed` | retry; the boundary stays strict |
| pgvector down | psycopg error -> `RetrievalError` | `503 retrieval_unavailable`; app still starts and serves health | restore the database; queries recover on their own |

## Testing

```bash
make test     # pytest with coverage
make lint     # ruff check + format check
```

118 tests pass offline; the Postgres integration test is skipped unless `DATABASE_URL` is set (CI runs it against a `pgvector/pgvector:pg16` service container). Coverage is 92% overall with every domain module at 100%; the uncovered code is mostly SQL execution paths that only run against a live database.

What is covered: all three graph routes and the threshold boundary, web-search failure handling, citation rejection, grader/output validation, idempotent ingestion, API contract and error mapping, eval metric math on a tiny fixture, dataset integrity, and the full offline wiring through `TestClient`.

## Project layout

```text
src/
  api/        FastAPI app factory, routes, strict schemas, typed error mapping
  domain/     LangGraph state machine, grader, generator, prompts, service, ports
  infra/      pgvector + in-memory repositories, embeddings, LLM clients, web search, RRF
evals/        dataset.jsonl (50 cases), corpus.jsonl, web_index.jsonl, run_eval.py, metrics.py
results/      stub-baseline.json (generated by an actual stub run)
tests/        unit, api and integration suites (integration auto-skips without DATABASE_URL)
docs/adr/     architecture decision records
```

## License

MIT. See [LICENSE](LICENSE).
