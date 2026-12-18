from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from evals.run_eval import EvalCase, load_cases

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
