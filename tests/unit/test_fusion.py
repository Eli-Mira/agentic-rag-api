from __future__ import annotations

import pytest

from infra.fusion import fused_top_k, reciprocal_rank_fusion


def test_rrf_scores_descend_with_rank() -> None:
    scores = reciprocal_rank_fusion([["a", "b"]], k=60)
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["b"] == pytest.approx(1 / 62)


def test_rrf_sums_contributions_across_rankings() -> None:
    scores = reciprocal_rank_fusion([["a", "b"], ["b", "a"]], k=60)
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)


def test_rrf_prefers_document_ranked_well_in_both_lists() -> None:
    fused = fused_top_k([["a", "b", "c"], ["b", "c", "a"]], limit=3)
    assert fused[0][0] == "b"
    assert [doc_id for doc_id, _ in fused] == ["b", "a", "c"]


def test_rrf_empty_rankings() -> None:
    assert reciprocal_rank_fusion([]) == {}
    assert fused_top_k([], limit=5) == []


def test_rrf_rejects_invalid_k() -> None:
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], k=0)


def test_fused_top_k_limits() -> None:
    assert len(fused_top_k([["a", "b", "c"]], limit=2)) == 2
