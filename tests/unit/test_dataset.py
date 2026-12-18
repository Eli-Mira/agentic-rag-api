from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from evals.run_eval import (
    CorpusDoc,
    EvalCase,
    build_service,
    load_cases,
    load_jsonl,
    run_cases,
    summarize,
)
from infra.config import Settings

_ROOT = Path(__file__).resolve().parents[2]


def test_dataset_has_at_least_fifty_cases_with_the_documented_split() -> None:
    cases = load_cases(_ROOT / "evals" / "dataset.jsonl")
    assert len(cases) >= 50
    kinds = [case.kind for case in cases]
    assert kinds.count("local") == 35
    assert kinds.count("web_fallback") == 10
    assert kinds.count("unanswerable") == 5


def test_dataset_ids_are_unique() -> None:
    cases = load_cases(_ROOT / "evals" / "dataset.jsonl")
    assert len({case.id for case in cases}) == len(cases)


def _sources(name: str) -> set[str]:
    lines = (_ROOT / "evals" / name).read_text(encoding="utf-8").splitlines()
    return {json.loads(line)["source"] for line in lines if line.strip()}


def test_expected_sources_refer_to_documents_in_the_matching_index() -> None:
    cases = load_cases(_ROOT / "evals" / "dataset.jsonl")
    corpus = _sources("corpus.jsonl")
    web_index = _sources("web_index.jsonl")
    for case in cases:
        allowed = corpus if case.kind == "local" else web_index
        assert set(case.expected_sources) <= allowed, case.id


def test_readme_eval_table_matches_the_committed_baseline() -> None:
    baseline = json.loads((_ROOT / "results" / "stub-baseline.json").read_text(encoding="utf-8"))
    metrics = baseline["metrics"]
    readme = (_ROOT / "README.md").read_text(encoding="utf-8")
    rows = {
        "Route accuracy": f"{metrics['route_accuracy']:.4f}",
        "Citation precision": f"{metrics['citation_precision']:.4f}",
        "Refusal accuracy": f"{metrics['refusal_accuracy']:.4f}",
        "p95 latency": f"{metrics['p95_latency_ms']} ms",
        "Mean latency": f"{metrics['mean_latency_ms']} ms",
        "Cost per 1,000 queries": f"${metrics['cost_per_1000_queries_usd']:.2f}",
    }
    table: dict[str, str] = {}
    for line in readme.splitlines():
        cells = [cell.strip() for cell in line.split("|")[1:-1]]
        if line.startswith("|") and len(cells) == 2:
            table[cells[0]] = cells[1]
    for label, value in rows.items():
        assert label in table, f"README eval table is missing {label!r}"
        assert table[label].startswith(value), f"README eval row {label!r} is stale"


def test_committed_baseline_metrics_reproduce_from_a_fresh_stub_run() -> None:
    settings = Settings(_env_file=None)
    corpus = [
        CorpusDoc.model_validate(row.model_dump())
        for row in load_jsonl(_ROOT / "evals" / "corpus.jsonl", CorpusDoc)
    ]
    web_index = [
        CorpusDoc.model_validate(row.model_dump())
        for row in load_jsonl(_ROOT / "evals" / "web_index.jsonl", CorpusDoc)
    ]
    service, llm = build_service("stub", settings, corpus, web_index)
    results = run_cases(service, llm, load_cases(_ROOT / "evals" / "dataset.jsonl"))
    fresh = summarize(results, "stub", settings)["metrics"]
    committed = json.loads((_ROOT / "results" / "stub-baseline.json").read_text(encoding="utf-8"))[
        "metrics"
    ]
    assert fresh == committed


def test_case_rejects_route_that_contradicts_kind() -> None:
    with pytest.raises(ValidationError):
        EvalCase(
            id="x",
            question="q",
            kind="unanswerable",
            expected_route="local",
        )


def test_answerable_case_requires_expected_sources() -> None:
    with pytest.raises(ValidationError):
        EvalCase(id="x", question="q", kind="local", expected_route="local")
