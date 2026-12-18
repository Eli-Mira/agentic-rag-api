"""Web search adapters used by the fallback node."""

from __future__ import annotations

from collections.abc import Sequence

import httpx

from domain.errors import WebSearchError
from domain.models import ScoredChunk
from domain.text import overlap_score


class StubWebSearch:
    """Deterministic in-memory search over a small document index.

    Returns the documents whose lexical overlap with the question clears
    ``min_score``. Used by tests and ``--mode stub`` evals; it is not a search
    engine and never touches the network.
    """

    def __init__(
        self,
        documents: Sequence[tuple[str, str]],
        *,
        min_score: float = 0.5,
        top_k: int = 3,
    ) -> None:
        self._documents = [(source, content) for source, content in documents]
        self._min_score = min_score
        self._top_k = top_k

    def search(self, question: str) -> list[ScoredChunk]:
        scored = []
        for index, (source, content) in enumerate(self._documents):
            score = overlap_score(question, f"{source} {content}")
            if score >= self._min_score:
                scored.append((score, index, source, content))
        scored.sort(key=lambda row: (-row[0], row[1]))
        return [
            ScoredChunk(
                chunk_id=f"web-{index}",
                source=source,
                content=content,
                score=score,
            )
            for score, index, source, content in scored[: self._top_k]
        ]


class HttpWebSearch:
    """Generic HTTP search adapter.

    Expects a JSON endpoint at ``WEB_SEARCH_URL`` that accepts ``?q=<query>``
    and returns ``{"results": [{"title", "url", "content"}]}``. No vendor is
    hardcoded; point it at whatever search proxy you run.

    Results are scored 1.0: the upstream engine already ranked them and the
    fallback node does not threshold web results. ``StubWebSearch`` computes
    lexical overlap instead because it filters on that score.
    """

    def __init__(
        self,
        *,
        url: str,
        api_key: str | None = None,
        timeout_seconds: float = 10.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._url = url
        self._api_key = api_key
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(timeout=timeout_seconds)

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def search(self, question: str) -> list[ScoredChunk]:
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        try:
            response = self._client.get(self._url, params={"q": question}, headers=headers)
        except httpx.TimeoutException as exc:
            raise WebSearchError("web search timed out") from exc
        except httpx.HTTPError as exc:
            raise WebSearchError("web search request failed") from exc

        if response.status_code != 200:
            raise WebSearchError(f"web search returned HTTP {response.status_code}")

        try:
            results = response.json().get("results") or []
        except (ValueError, AttributeError) as exc:
            raise WebSearchError("web search returned a malformed response") from exc

        chunks = []
        for index, result in enumerate(results[:10]):
            if not isinstance(result, dict):
                continue
            content = result.get("content") or result.get("snippet")
            url = result.get("url")
            if not isinstance(content, str) or not content.strip():
                continue
            if not isinstance(url, str) or not url.strip():
                continue
            chunks.append(
                ScoredChunk(
                    chunk_id=f"web-{index}",
                    source=url,
                    content=content,
                    score=1.0,
                )
            )
        return chunks
