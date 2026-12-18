"""Typed application errors.

Domain and infrastructure raise these; the API layer maps them to HTTP
responses. No error carries the raw LLM output or user content, so nothing
sensitive can leak through an API error body.
"""

from __future__ import annotations


class RagError(Exception):
    """Base class for all application errors."""


class ServiceUnavailableError(RagError):
    """The application is not ready to serve requests yet."""


class RetrievalError(RagError):
    """The document store could not be reached or queried."""


class EmbeddingError(RagError):
    """The embedding provider failed or returned a malformed response."""


class WebSearchError(RagError):
    """The web search adapter failed or was unreachable."""


class LLMError(RagError):
    """The language model call failed."""


class LLMTimeoutError(LLMError):
    """The language model call exceeded its timeout."""


class LLMOutputError(LLMError):
    """The language model returned output that failed structured validation."""


class CitationValidationError(LLMOutputError):
    """The model cited a chunk id that was never retrieved."""
