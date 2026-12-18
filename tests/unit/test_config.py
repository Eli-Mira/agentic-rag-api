from __future__ import annotations

import pytest

from infra.config import Settings


def test_settings_defaults_are_offline_safe(monkeypatch) -> None:
    for name in (
        "OPENAI_API_KEY",
        "DATABASE_URL",
        "LLM_PROVIDER",
        "EMBEDDING_PROVIDER",
        "RELEVANCE_THRESHOLD",
        "TOP_K",
    ):
        monkeypatch.delenv(name, raising=False)
    settings = Settings(_env_file=None)
    assert settings.llm_provider == "stub"
    assert settings.embedding_provider == "stub"
    assert settings.database_url is None
    assert settings.top_k == 6
    assert settings.relevance_threshold == 0.5


def test_settings_validate_ranges() -> None:
    with pytest.raises(ValueError):
        Settings(_env_file=None, relevance_threshold=1.5)
    with pytest.raises(ValueError):
        Settings(_env_file=None, top_k=0)


def test_api_key_is_masked_in_repr() -> None:
    settings = Settings(_env_file=None, openai_api_key="sk-not-a-real-key")
    assert "sk-not-a-real-key" not in repr(settings)
    assert settings.openai_api_key is not None
    assert settings.openai_api_key.get_secret_value() == "sk-not-a-real-key"


def test_environment_variables_override_defaults(monkeypatch) -> None:
    monkeypatch.setenv("TOP_K", "3")
    monkeypatch.setenv("RELEVANCE_THRESHOLD", "0.7")
    settings = Settings(_env_file=None)
    assert settings.top_k == 3
    assert settings.relevance_threshold == 0.7
