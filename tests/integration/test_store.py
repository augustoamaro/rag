"""Writing notes and their chunks to the index."""

from datetime import UTC, datetime

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from rag.db.models import Chunk, Document
from rag.index.store import delete_documents, document_hashes, save_document
from rag.ingest.chunking import chunk_fixed
from rag.ingest.notes import parse_note
from tests.fakes import FakeEmbedder

pytestmark = pytest.mark.integration

MODIFIED_AT = datetime(2026, 12, 5, tzinfo=UTC)


async def _save(session: AsyncSession, path: str, text: str) -> None:
    note = parse_note(path, text)
    chunks = chunk_fixed(note.body, size=500, overlap=75)
    embeddings = await FakeEmbedder().embed_documents([chunk.text for chunk in chunks])
    await save_document(session, note, MODIFIED_AT, chunks, embeddings)


async def test_saved_note_is_stored_with_its_chunks(session: AsyncSession) -> None:
    text = "---\ntags: [cafe]\n---\n# Café\n\n## Moagem\n\nMédia."
    await _save(session, "cafe/extracao.md", text)

    document = await session.scalar(select(Document))
    chunk = await session.scalar(select(Chunk))

    assert document is not None and chunk is not None
    assert (document.path, document.title, document.frontmatter) == (
        "cafe/extracao.md",
        "Café",
        {"tags": ["cafe"]},
    )
    assert chunk.heading_path == "Café"
    assert chunk.text.endswith("Média.")
    assert chunk.embedding is not None


async def test_tags_and_links_are_stored_with_the_document(session: AsyncSession) -> None:
    await _save(session, "ia/busca.md", "---\ntags: [ia]\n---\n# Busca\n\nVer [[embeddings]]. #rrf")

    document = await session.scalar(select(Document))

    assert document is not None
    assert (document.tags, document.links) == (["ia", "rrf"], ["embeddings"])


async def test_saving_again_replaces_the_previous_version(session: AsyncSession) -> None:
    await _save(session, "cafe/extracao.md", "# Café\n\nVersão um.")
    await _save(session, "cafe/extracao.md", "# Café\n\nVersão dois.")

    texts = (await session.scalars(select(Chunk.text))).all()

    assert texts == ["# Café\n\nVersão dois."]


async def test_hashes_and_deletion_by_path(session: AsyncSession) -> None:
    await _save(session, "a.md", "# A")
    await _save(session, "b.md", "# B")

    assert set(await document_hashes(session)) == {"a.md", "b.md"}

    assert await delete_documents(session, ["a.md"]) == 1
    assert set(await document_hashes(session)) == {"b.md"}
    assert await session.scalar(select(func.count()).select_from(Chunk)) == 1
