"""Keyword search with Postgres full-text search over the indexed example corpus."""

from collections.abc import AsyncIterator
from functools import partial
from pathlib import Path

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from rag.ingest.chunking import chunk_by_headings
from rag.ingest.pipeline import ingest
from rag.retrieve.lexical import keyword_search
from tests.fakes import FakeEmbedder

pytestmark = pytest.mark.integration

EXAMPLE_CORPUS = Path(__file__).parents[2] / "examples" / "corpus"


@pytest.fixture
async def indexed(
    session_factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[AsyncSession]:
    chunker = partial(chunk_by_headings, max_tokens=800, min_tokens=100)
    await ingest([EXAMPLE_CORPUS], session_factory, FakeEmbedder(), chunker)
    async with session_factory() as session:
        yield session


async def test_an_exact_term_finds_its_note(indexed: AsyncSession) -> None:
    hits = await keyword_search(indexed, "RRF", k=3)

    assert hits[0].path == "ia/busca-hibrida.md"


async def test_accents_and_plurals_do_not_matter(indexed: AsyncSession) -> None:
    hits = await keyword_search(indexed, "reservas de emergencia", k=3)

    assert hits[0].path == "financas/reserva.md"


async def test_a_question_matches_on_any_of_its_words(indexed: AsyncSession) -> None:
    hits = await keyword_search(indexed, "quanto devo guardar na reserva?", k=3)

    assert hits[0].path == "financas/reserva.md"


async def test_hits_are_ranked_from_one_with_decreasing_scores(indexed: AsyncSession) -> None:
    hits = await keyword_search(indexed, "busca por vetores e palavras", k=5)

    assert [hit.rank for hit in hits] == list(range(1, len(hits) + 1))
    assert [hit.score for hit in hits] == sorted((hit.score for hit in hits), reverse=True)


async def test_words_absent_from_the_notes_find_nothing(indexed: AsyncSession) -> None:
    assert await keyword_search(indexed, "xilofone", k=3) == []


async def test_a_question_of_only_stopwords_finds_nothing(indexed: AsyncSession) -> None:
    assert await keyword_search(indexed, "o que é de", k=3) == []
