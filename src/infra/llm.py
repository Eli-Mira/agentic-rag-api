"""LLM boundary: protocol, OpenAI-compatible client, and a deterministic stub."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Protocol

import httpx

from domain.errors import LLMError, LLMTimeoutError
from domain.text import overlap_score, tokenize


@dataclass(frozen=True)
class Completion:
    """Raw model output plus usage accounting."""

    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0


class LLMClient(Protocol):
    def complete(self, *, system: str, user: str) -> Completion:
        """Run one completion. Raise LLMError/LLMTimeoutError on failure."""
        ...


class OpenAICompatibleLLM:
    """Chat-completions client for any OpenAI-compatible endpoint."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 30.0,
        input_price_per_1m: float = 0.0,
        output_price_per_1m: float = 0.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._endpoint = f"{base_url.rstrip('/')}/chat/completions"
        self._api_key = api_key
        self._model = model
        self._input_price = input_price_per_1m
        self._output_price = output_price_per_1m
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(timeout=timeout_seconds)
        self.spent_usd = 0.0

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def complete(self, *, system: str, user: str) -> Completion:
        payload = {
            "model": self._model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        try:
            response = self._client.post(
                self._endpoint,
                json=payload,
                headers={"Authorization": f"Bearer {self._api_key}"},
            )
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError("language model request timed out") from exc
        except httpx.HTTPError as exc:
            raise LLMError("language model request failed") from exc

        if response.status_code != 200:
            raise LLMError(f"language model endpoint returned HTTP {response.status_code}")

        try:
            data = response.json()
            content = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError("language model returned a malformed response") from exc
        if not isinstance(content, str) or not content.strip():
            raise LLMError("language model returned empty content")

        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        cost = (
            prompt_tokens / 1_000_000 * self._input_price
            + completion_tokens / 1_000_000 * self._output_price
        )
        self.spent_usd += cost
        return Completion(
            text=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost,
        )


_QUESTION_RE = re.compile(r"<question>(.*?)</question>", re.DOTALL)
_CHUNKS_RE = re.compile(r"<chunks>(.*?)</chunks>", re.DOTALL)
_SOURCES_RE = re.compile(r"<sources>(.*?)</sources>", re.DOTALL)


class StubLLM:
    """Deterministic, offline LLM stand-in for tests and ``--mode stub`` evals.

    It reads the JSON payloads this project puts in its prompts and emits valid
    responses using lexical overlap. It is a heuristic, not a language model,
    and its outputs are labelled as stub results everywhere they are reported.
    """

    spent_usd = 0.0

    def complete(self, *, system: str, user: str) -> Completion:
        if "TASK: grade_relevance" in system:
            return Completion(text=self._grade(user))
        if "TASK: answer_question" in system:
            return Completion(text=self._answer(user))
        raise LLMError("stub cannot serve this prompt")

    def _grade(self, user: str) -> str:
        question = _extract(_QUESTION_RE, user, "question")
        rows = _rows(_extract(_CHUNKS_RE, user, "chunks"))
        grades = []
        for row in rows:
            score = overlap_score(question, f"{row['source']} {row['content']}")
            grades.append(
                {
                    "chunk_id": row["chunk_id"],
                    "relevance": round(score, 4),
                    "reason": f"lexical overlap {score:.2f}",
                }
            )
        return json.dumps({"grades": grades})

    def _answer(self, user: str) -> str:
        question = _extract(_QUESTION_RE, user, "question")
        rows = _rows(_extract(_SOURCES_RE, user, "sources"))
        if not rows:
            raise LLMError("stub received no sources")

        def score(row: dict[str, str]) -> float:
            return overlap_score(question, f"{row['source']} {row['content']}")

        best = max(rows, key=score)
        best_score = score(best)
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", best["content"]) if s.strip()]
        terms = set(tokenize(question))
        chosen = next(
            (s for s in sentences if terms & set(tokenize(s))),
            sentences[0] if sentences else best["content"],
        )
        confidence = round(min(0.95, max(0.05, best_score)), 4)
        return json.dumps(
            {"answer": chosen, "citations": [best["chunk_id"]], "confidence": confidence}
        )


def _extract(pattern: re.Pattern[str], text: str, label: str) -> str:
    match = pattern.search(text)
    if match is None:
        raise LLMError(f"stub prompt is missing the {label} section")
    return match.group(1).strip()


def _rows(raw_json: str) -> list[dict[str, str]]:
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise LLMError("stub prompt payload is not valid JSON") from exc
    if not isinstance(parsed, list):
        raise LLMError("stub prompt payload is not a list")
    return [row for row in parsed if isinstance(row, dict)]
