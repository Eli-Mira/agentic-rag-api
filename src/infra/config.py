"""Environment-driven configuration with validated defaults."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All runtime configuration. Secrets are wrapped so they never repr()."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Agentic RAG API"
    app_version: str = "0.1.0"
    environment: Literal["development", "test", "production"] = "development"

    # Storage
    database_url: str | None = None

    # Providers
    llm_provider: Literal["stub", "openai"] = "stub"
    embedding_provider: Literal["stub", "openai"] = "stub"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: SecretStr | None = None
    llm_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = Field(default=1536, ge=8, le=8192)

    # Retrieval / graph
    top_k: int = Field(default=6, ge=1, le=50)
    relevance_threshold: float = Field(default=0.5, ge=0.0, le=1.0)

    # Web fallback
    web_search_url: str | None = None
    web_search_api_key: SecretStr | None = None

    # LLM HTTP
    llm_timeout_seconds: float = Field(default=30.0, gt=0, le=300)

    # Cost accounting (USD per 1M tokens); 0 means "unknown / not configured".
    llm_input_price_per_1m: float = Field(default=0.0, ge=0)
    llm_output_price_per_1m: float = Field(default=0.0, ge=0)


@lru_cache
def get_settings() -> Settings:
    return Settings()
