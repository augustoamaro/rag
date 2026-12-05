"""Incremental ingestion of a corpus folder."""

import shutil
from functools import partial
from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from rag.db.models import Document
from rag.ingest.chunking import chunk_fixed
from rag.ingest.discovery import find_notes
from rag.ingest.pipeline import ingest
from tests.fakes import FakeEmbedder

pytestmark = pytest.mark.integration

EXAMPLE_CORPUS = Path(__file__).parents[2] / "examples" / "corpus"
CHUNKER = partial(chunk_fixed, size=500, overlap=75)


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    return Path(shutil.copytree(EXAMPLE_CORPUS, tmp_path / "corpus"))


async def _ingest(roots: list[Path], factory: async_sessionmaker[AsyncSession], full=False):
    return await ingest(roots, factory, FakeEmbedder(), CHUNKER, full=full)


async def test_first_run_indexes_every_note(
    corpus: Path, session_factory: async_sessionmaker[AsyncSession]
) -> None:
    report = await _ingest([corpus], session_factory)

    assert sorted(report.added) == find_notes(corpus)
    async with session_factory() as session:
        paths = (await session.scalars(select(Document.path))).all()
    assert sorted(paths) == find_notes(corpus)


async def test_second_run_skips_unchanged_notes(
    corpus: Path, session_factory: async_sessionmaker[AsyncSession]
) -> None:
    await _ingest([corpus], session_factory)

    report = await _ingest([corpus], session_factory)

    assert report.added == report.updated == report.deleted == []
    assert report.unchanged == len(find_notes(corpus))


async def test_full_run_reindexes_unchanged_notes(
    corpus: Path, session_factory: async_sessionmaker[AsyncSession]
) -> None:
    await _ingest([corpus], session_factory)

    report = await _ingest([corpus], session_factory, full=True)

    assert sorted(report.updated) == find_notes(corpus)


async def test_edited_and_removed_notes_are_synced(
    corpus: Path, session_factory: async_sessionmaker[AsyncSession]
) -> None:
    await _ingest([corpus], session_factory)
    (corpus / "cafe/extracao.md").write_text("# Extração\n\nNova versão.", encoding="utf-8")
    (corpus / "corrida/treino.md").unlink()

    report = await _ingest([corpus], session_factory)

    assert report.updated == ["cafe/extracao.md"]
    assert report.deleted == ["corrida/treino.md"]


async def test_a_broken_note_is_reported_and_the_rest_indexed(
    corpus: Path, session_factory: async_sessionmaker[AsyncSession]
) -> None:
    (corpus / "quebrada.md").write_text("---\ntags: [x\n---\n# Quebrada\n", encoding="utf-8")

    report = await _ingest([corpus], session_factory)

    assert list(report.failed) == ["quebrada.md"]
    assert len(report.added) == len(find_notes(corpus)) - 1


async def test_same_relative_path_in_two_folders_is_rejected(
    tmp_path: Path, session_factory: async_sessionmaker[AsyncSession]
) -> None:
    for folder in ("vault", "study"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "index.md").write_text("# Índice\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"index\.md"):
        await _ingest([tmp_path / "vault", tmp_path / "study"], session_factory)


async def test_a_missing_folder_fails_before_anything_is_deleted(
    corpus: Path, tmp_path: Path, session_factory: async_sessionmaker[AsyncSession]
) -> None:
    await _ingest([corpus], session_factory)
    shutil.rmtree(corpus)

    with pytest.raises(FileNotFoundError, match="corpus"):
        await _ingest([corpus], session_factory)

    async with session_factory() as session:
        assert (await session.scalars(select(Document.path))).all() != []
