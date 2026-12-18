"""Small, deterministic text utilities shared by retrieval, grading and stubs."""

from __future__ import annotations

import re

_WORD_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "me",
        "might",
        "must",
        "my",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "should",
        "so",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    ]
)


def _stem(token: str) -> str:
    """Crude plural folding so 'citations' matches 'citation'.

    Deliberately not a real stemmer: it only removes a trailing plural 's' or
    turns 'ies' into 'y'. Anything more is a dependency (nltk/spacy) this
    project does not need.
    """
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """Lowercase, fold plurals and drop stopwords."""
    return [_stem(t) for t in _WORD_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


def overlap_score(query: str, document: str) -> float:
    """Fraction of distinct query terms present in the document, in [0, 1]."""
    query_terms = set(tokenize(query))
    if not query_terms:
        return 0.0
    document_terms = set(tokenize(document))
    return len(query_terms & document_terms) / len(query_terms)


def truncate(text: str, limit: int) -> str:
    """Collapse whitespace and cut to at most ``limit`` characters, word-aware.

    The ellipsis counts toward the limit, so the result is never longer than
    ``limit``; a limit of 3 or less has no room for it and returns a hard cut.
    """
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    if limit <= 3:
        return collapsed[:limit]
    cut = collapsed[: limit - 3].rsplit(" ", 1)[0] or collapsed[: limit - 3]
    return f"{cut}..."


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity; 0.0 when either vector is empty or zero-length."""
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)
