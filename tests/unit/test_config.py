"""Tests for settings loaded from the environment."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from rag.config import Settings

DATABASE_URL = "postgresql+asyncpg://rag:rag@localhost:5432/rag"


def test_database_url_is_read_from_prefixed_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_DATABASE_URL", DATABASE_URL)

    settings = Settings(_env_file=None)

    assert str(settings.database_url) == DATABASE_URL


def test_missing_database_url_fails_at_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RAG_DATABASE_URL", raising=False)

    with pytest.raises(ValidationError, match="database_url"):
        Settings(_env_file=None)


def test_non_postgres_database_url_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_DATABASE_URL", "sqlite:///rag.db")

    with pytest.raises(ValidationError, match="database_url"):
        Settings(_env_file=None)


def test_corpus_paths_are_split_on_commas_and_expanded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_DATABASE_URL", DATABASE_URL)
    monkeypatch.setenv("RAG_CORPUS_PATHS", "~/notes, /srv/study")

    settings = Settings(_env_file=None)

    assert settings.corpus_paths == [Path.home() / "notes", Path("/srv/study")]


def test_model_defaults_match_the_spec(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_DATABASE_URL", DATABASE_URL)

    settings = Settings(_env_file=None)

    assert settings.embedding_model == "qwen3-embedding:0.6b"
    assert settings.generation_model == "claude-opus-5-5"
    assert settings.top_k == 6
