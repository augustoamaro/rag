"""The migrated schema stores documents, chunks and their embeddings."""

from datetime import UTC, datetime

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from rag.db.models import EMBEDDING_DIMENSIONS, Chunk, Document

pytestmark = pytest.mark.integration


def _document(path: str = "cafe/extracao.md") -> Document:
    return Document(
        path=path,
        title="Extração do café",
        content_hash="a" * 64,
        frontmatter={"tags": ["cafe"]},
        modified_at=datetime(2026, 12, 5, tzinfo=UTC),
    )


def _chunk(position: int, embedding: list[float] | None = None) -> Chunk:
    return Chunk(
        position=position,
        heading_path="Extração do café > Amargor",
        text="Se o café sai com gosto queimado, moa mais grosso.",
        token_count=12,
        content_hash="b" * 64,
        embedding=embedding,
    )


def _unit_vector(axis: int) -> list[float]:
    vector = [0.0] * EMBEDDING_DIMENSIONS
    vector[axis] = 1.0
    return vector


async def test_migrations_enable_pgvector(session: AsyncSession) -> None:
    result = await session.execute(text("SELECT extname FROM pg_extension"))

    assert "vector" in set(result.scalars())


async def test_chunk_embedding_round_trips(session: AsyncSession) -> None:
    document = _document()
    document.chunks.append(_chunk(0, embedding=_unit_vector(3)))
    session.add(document)
    await session.flush()
    session.expunge_all()

    stored = await session.scalar(select(Chunk))

    assert stored is not None
    assert list(stored.embedding) == _unit_vector(3)


async def test_nearest_chunk_comes_first_by_cosine_distance(session: AsyncSession) -> None:
    document = _document()
    document.chunks.extend([_chunk(0, _unit_vector(0)), _chunk(1, _unit_vector(1))])
    session.add(document)
    await session.flush()

    query = _unit_vector(1)
    nearest = await session.scalar(
        select(Chunk).order_by(Chunk.embedding.cosine_distance(query)).limit(1)
    )

    assert nearest is not None
    assert nearest.position == 1


async def test_deleting_a_document_deletes_its_chunks(session: AsyncSession) -> None:
    document = _document()
    document.chunks.extend([_chunk(0), _chunk(1)])
    session.add(document)
    await session.flush()

    await session.delete(document)
    await session.flush()

    assert await session.scalar(select(func.count()).select_from(Chunk)) == 0


async def test_document_paths_are_unique(session: AsyncSession) -> None:
    session.add_all([_document("a.md"), _document("a.md")])

    with pytest.raises(IntegrityError, match="unique"):
        await session.flush()
