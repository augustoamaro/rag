"""The command-line entry point: commands exist and bad configuration stops early."""

import pytest
from typer.testing import CliRunner

from rag.cli import app

runner = CliRunner()


def test_help_lists_the_phase_one_commands() -> None:
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    for command in ("ingest", "search", "ask"):
        assert command in result.output


def test_ingest_without_corpus_paths_explains_what_to_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir("/")  # no .env here
    monkeypatch.setenv("RAG_DATABASE_URL", "postgresql+asyncpg://rag:rag@localhost:5432/rag")
    monkeypatch.delenv("RAG_CORPUS_PATHS", raising=False)

    result = runner.invoke(app, ["ingest"])

    assert result.exit_code == 1
    assert "RAG_CORPUS_PATHS" in result.output
