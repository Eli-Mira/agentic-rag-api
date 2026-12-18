from __future__ import annotations

from dataclasses import dataclass

import pytest

from evals.metrics import (
    citation_precision,
    cost_per_1000_queries,
    mean,
    percentile,
    refusal_accuracy,
    route_accuracy,
)


@dataclass(frozen=True)
class Outcome:
    actual_route: str
    expected_route: str
    expected_sources: list[str]
    cited_sources: list[str]


def test_percentile_nearest_rank() -> None:
    values = [1.0, 2.0, 3.0, 4.0]
    assert percentile(values, 0) == 1.0
    assert percentile(values, 50) == 2.0
    assert percentile(values, 51) == 3.0
    assert percentile(values, 100) == 4.0
    assert percentile([], 95) == 0.0
    with pytest.raises(ValueError):
        percentile(values, 101)


def test_mean() -> None:
    assert mean([1.0, 3.0]) == 2.0
    assert mean([]) == 0.0


def test_citation_precision_on_tiny_fixture() -> None:
    outcomes = [
        Outcome("local", "local", ["a"], ["a", "a"]),  # 1.0
        Outcome("local", "local", ["a"], ["a", "b"]),  # 0.5
        Outcome("web_fallback", "web_fallback", ["w"], ["w"]),  # 1.0
        Outcome("refused", "refused", [], []),  # excluded
    ]
    assert citation_precision(outcomes) == pytest.approx((1.0 + 0.5 + 1.0) / 3)


def test_citation_precision_penalises_answered_case_without_citations() -> None:
    assert citation_precision([Outcome("local", "local", ["a"], [])]) == 0.0


def test_refusal_accuracy() -> None:
    outcomes = [
        Outcome("refused", "refused", [], []),
        Outcome("local", "refused", [], ["a"]),  # wrongly answered
        Outcome("local", "local", ["a"], ["a"]),
        Outcome("refused", "local", [], []),  # wrongly refused
    ]
    assert refusal_accuracy(outcomes) == 0.5


def test_refusal_accuracy_ignores_which_answer_route_was_taken() -> None:
    # Documented semantics: refusal accuracy is refuse-vs-answer only;
    # choosing web_fallback where local was expected is a routing miss, not a
    # refusal miss. Route accuracy is the metric that catches it.
    outcomes = [Outcome("web_fallback", "local", ["a"], ["a"])]
    assert refusal_accuracy(outcomes) == 1.0
    assert route_accuracy(outcomes) == 0.0


def test_route_accuracy() -> None:
    outcomes = [
        Outcome("local", "local", ["a"], ["a"]),
        Outcome("refused", "web_fallback", [], []),
    ]
    assert route_accuracy(outcomes) == 0.5


def test_cost_per_1000_queries() -> None:
    assert cost_per_1000_queries(0.0004) == pytest.approx(0.4)
    assert cost_per_1000_queries(0.0) == 0.0
