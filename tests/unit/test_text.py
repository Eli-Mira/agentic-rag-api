from __future__ import annotations

import pytest

from domain.text import cosine_similarity, overlap_score, tokenize, truncate


def test_tokenize_folds_plurals_and_drops_stopwords() -> None:
    assert tokenize("How are the citations resolved?") == ["citation", "resolved"]


def test_tokenize_handles_ies_plural() -> None:
    assert tokenize("policies") == ["policy"]


def test_overlap_score_counts_query_terms_found() -> None:
    assert overlap_score("token bucket limiter", "the token bucket refills") == pytest.approx(2 / 3)


def test_overlap_score_is_zero_for_empty_query() -> None:
    assert overlap_score("", "anything") == 0.0


def test_overlap_score_is_zero_when_nothing_matches() -> None:
    assert overlap_score("kubernetes", "database connections are pooled") == 0.0


def test_cosine_similarity_identical_vectors() -> None:
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)


def test_cosine_similarity_orthogonal_and_zero_vectors() -> None:
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([0.0, 0.0], [1.0, 1.0]) == 0.0
    assert cosine_similarity([1.0], [1.0, 2.0]) == 0.0


def test_truncate_keeps_short_text_and_cuts_long_text() -> None:
    assert truncate("short", 10) == "short"
    assert truncate("one two three four", 9) == "one..."


@pytest.mark.parametrize(
    ("text", "limit"),
    [
        ("a b c d e f g", 7),
        ("x y", 1),
        ("one two three four", 9),
        ("abcdefghij", 4),
        ("single-long-token", 5),
        ("collapsed   whitespace   here", 12),
    ],
)
def test_truncate_never_exceeds_the_limit(text: str, limit: int) -> None:
    assert len(truncate(text, limit)) <= limit
