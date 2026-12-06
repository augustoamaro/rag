"""The command-line entry point: commands exist and bad configuration stops early."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from rag import cli
from rag.cli import app
from rag.config import Settings
from rag.retrieve.hits import Hit
from rag.retrieve.pipeline import Retrieval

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


def _abstained_retrieval(question: str) -> Retrieval:
    hit = Hit(
        chunk_id=1, path="a.md", title="A", heading_path="A", text="unrelated", rank=1, score=0.0
    )
    return Retrieval(question, "hybrid", [hit], {}, abstained=True)


def test_ask_says_not_found_without_calling_claude_when_retrieval_abstains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_retrieve(
        settings: Settings, question: str, k: int, mode: object, rerank: object
    ) -> Retrieval:
        return _abstained_retrieval(question)

    def no_claude(settings: Settings) -> None:
        raise AssertionError("Claude must not be called")

    monkeypatch.setenv("RAG_DATABASE_URL", "postgresql+asyncpg://rag:rag@localhost:5432/rag")
    monkeypatch.setattr(cli, "_retrieve", fake_retrieve)
    monkeypatch.setattr(cli, "make_generator", no_claude)

    result = runner.invoke(app, ["ask", "capital da Austrália?"])

    assert result.exit_code == 0
    assert "I couldn't find that in your notes." in result.output


@pytest.mark.parametrize(
    ("configured", "flag", "loads"),
    [(True, None, True), (False, None, False), (True, False, False), (False, True, True)],
)
def test_the_rerank_flag_wins_over_the_setting(
    monkeypatch: pytest.MonkeyPatch, configured: bool, flag: bool | None, loads: bool
) -> None:
    sentinel = object()
    monkeypatch.setattr(cli, "make_reranker", lambda settings: sentinel)
    settings = Settings(database_url="postgresql+asyncpg://x@localhost/x", rerank=configured)

    assert (cli._reranker(settings, flag) is sentinel) is loads
