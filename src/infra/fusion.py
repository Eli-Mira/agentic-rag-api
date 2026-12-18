"""Reciprocal Rank Fusion (RRF) over ranked id lists."""

from __future__ import annotations

from collections.abc import Sequence


def reciprocal_rank_fusion(rankings: Sequence[Sequence[str]], *, k: int = 60) -> dict[str, float]:
    """Fuse ranked id lists into one score map.

    Each ranking contributes ``1 / (k + rank)`` per id, with rank starting at 1.
    ``k`` damps the influence of the top of any single ranking (the value from
    the original RRF paper is 60). Missing from a ranking simply means it adds
    nothing from that ranking.
    """
    if k < 1:
        raise ValueError("k must be >= 1")

    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return scores


def fused_top_k(
    rankings: Sequence[Sequence[str]], *, k: int = 60, limit: int
) -> list[tuple[str, float]]:
    """RRF scores sorted descending, ties broken by id for determinism."""
    scores = reciprocal_rank_fusion(rankings, k=k)
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return ordered[:limit]
