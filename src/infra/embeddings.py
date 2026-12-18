"""Embedding clients: a deterministic offline stub and an OpenAI-compatible HTTP client."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from typing import Protocol

import httpx

from domain.errors import EmbeddingError

_WORD_RE = re.compile(r"[a-z0-9]+")


class EmbeddingClient(Protocol):
    dimensions: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one vector per input text, in order."""
        ...


class DeterministicEmbeddingClient:
    """Hashed bag-of-words embedding. No model, no network, stable across machines.

    Each word is hashed to a dimension with a sign bit, counts are accumulated,
    and the vector is L2-normalised. It is a lexical embedding: it captures
    shared vocabulary, not meaning. Used for tests and ``--mode stub`` evals.
    """

    def __init__(self, dimensions: int = 1536) -> None:
        if dimensions < 8:
            raise ValueError("dimensions must be >= 8")
        self.dimensions = dimensions

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for word in _WORD_RE.findall(text.lower()):
            digest = hashlib.sha256(word.encode("utf-8")).digest()
            index = int.from_bytes(digest[:8], "big") % self.dimensions
            sign = 1.0 if digest[8] & 1 else -1.0
            vector[index] += sign
        norm = sum(value * value for value in vector) ** 0.5
        if norm == 0.0:
            return vector
        return [value / norm for value in vector]


class OpenAIEmbeddingClient:
    """OpenAI-compatible ``/embeddings`` endpoint."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        dimensions: int,
        timeout_seconds: float = 30.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.dimensions = dimensions
        self._model = model
        self._endpoint = f"{base_url.rstrip('/')}/embeddings"
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(timeout=timeout_seconds)

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        payload: dict[str, object] = {"model": self._model, "input": list(texts)}
        if self.dimensions:
            payload["dimensions"] = self.dimensions
        try:
            response = self._client.post(self._endpoint, json=payload, headers=self._headers)
        except httpx.TimeoutException as exc:
            raise EmbeddingError("embedding request timed out") from exc
        except httpx.HTTPError as exc:
            raise EmbeddingError("embedding request failed") from exc

        if response.status_code != 200:
            raise EmbeddingError(f"embedding endpoint returned HTTP {response.status_code}")

        try:
            data = response.json()
            rows = sorted(data["data"], key=lambda row: row["index"])
            vectors = [[float(value) for value in row["embedding"]] for row in rows]
        except (ValueError, KeyError, TypeError) as exc:
            raise EmbeddingError("embedding endpoint returned a malformed response") from exc

        if len(vectors) != len(texts) or any(len(v) != self.dimensions for v in vectors):
            raise EmbeddingError("embedding endpoint returned vectors with unexpected shape")
        return vectors
