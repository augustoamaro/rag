"""The command-line entry point: commands exist and bad configuration stops early."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from rag.cli import app

runner = CliRunner()


def test_help_lists_the_phase_one_commands() -> None:
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    for command in ("ingest", "search", "ask", "eval"):
        assert command in result.output


def test_ingest_without_corpus_paths_explains_what_to_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir("/")  # no .env here
    monkeypatch.setenv("RAG_DATABASE_URL", "postgresql+asyncpg://rag:rag@localhost:5432/rag")
    monkeypatch.delenv("RAG_CORPUS_PATHS", raising=False)

    result = runner.invoke(app, ["ingest"])

    assert result.exit_code == 1
    assert "RAG_CORPUS_PATHS" in result.output


def test_eval_without_a_golden_file_says_where_to_write_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RAG_DATABASE_URL", "postgresql+asyncpg://rag:rag@localhost:5432/rag")

    result = runner.invoke(app, ["eval", "--retrieval-only"])

    assert result.exit_code == 1
    assert "evals/private/golden.jsonl" in result.output


def test_full_eval_is_not_available_yet(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_DATABASE_URL", "postgresql+asyncpg://rag:rag@localhost:5432/rag")

    result = runner.invoke(app, ["eval", "--golden", "evals/golden.example.jsonl"])

    assert result.exit_code == 1
    assert "--retrieval-only" in result.output
