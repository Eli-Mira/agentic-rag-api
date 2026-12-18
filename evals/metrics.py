"""Pure metric functions for the evaluation harness.

Kept free of I/O so the math can be unit-tested on a tiny fixture.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol


class CaseOutcome(Protocol):
    """The slice of a case result the metrics need."""

    actual_route: str
    expected_route: str
    expected_sources: Sequence[str]
    cited_sources: Sequence[str]


def percentile(values: Sequence[float], p: float) -> float:
    """Nearest-rank percentile (p in [0, 100]); 0.0 for an empty sample."""
    if not 0.0 <= p <= 100.0:
        raise ValueError("p must be within [0, 100]")
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = math.ceil(p / 100.0 * len(ordered))
    index = min(max(rank - 1, 0), len(ordered) - 1)
    return float(ordered[index])


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def citation_precision(outcomes: Sequence[CaseOutcome]) -> float:
    """Mean per-answer fraction of citations that point at expected sources.

    Refused answers have no citations and are excluded; they are scored by
    refusal accuracy instead. An answered case with zero citations scores 0.0.
    """
    per_case: list[float] = []
    for outcome in outcomes:
        if outcome.actual_route == "refused":
            continue
        cited = list(outcome.cited_sources)
        if not cited:
            per_case.append(0.0)
            continue
        expected = set(outcome.expected_sources)
        per_case.append(sum(1 for source in cited if source in expected) / len(cited))
    return mean(per_case)


def refusal_accuracy(outcomes: Sequence[CaseOutcome]) -> float:
    """Fraction of cases whose refuse/answer decision matches the label."""
    if not outcomes:
        return 0.0
    correct = sum(
        1
        for outcome in outcomes
        if (outcome.actual_route == "refused") == (outcome.expected_route == "refused")
    )
    return correct / len(outcomes)


def route_accuracy(outcomes: Sequence[CaseOutcome]) -> float:
    """Fraction of cases with the exact expected route."""
    if not outcomes:
        return 0.0
    return sum(1 for outcome in outcomes if outcome.actual_route == outcome.expected_route) / len(
        outcomes
    )


def cost_per_1000_queries(mean_cost_usd: float) -> float:
    return mean_cost_usd * 1000.0
