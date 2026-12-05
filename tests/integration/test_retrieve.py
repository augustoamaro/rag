"""Dense (vector) retrieval over the indexed example corpus."""

from collections.abc import AsyncIterator
from functools import partial
from pathlib import Path

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from rag.ingest.chunking import chunk_fixed
from rag.ingest.pipeline import ingest
from rag.retrieve.dense import retrieve
from tests.fakes import FakeEmbedder

pytestmark = pytest.mark.integration

EXAMPLE_CORPUS = Path(__file__).parents[2] / "examples" / "corpus"


@pytest.fixture
async def indexed(
    session_factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[AsyncSession]:
    # Small chunks so each note yields several and the ranking has something to do.
    chunker = partial(chunk_fixed, size=40, overlap=5)
    await ingest([EXAMPLE_CORPUS], session_factory, FakeEmbedder(), chunker)
    async with session_factory() as session:
        yield session


async def test_the_passage_sharing_the_question_words_ranks_first(indexed: AsyncSession) -> None:
    retrieval = await retrieve(
        indexed, FakeEmbedder(), "proporção de café por litro de água no coado", k=3
    )

    top = retrieval.hits[0]
    assert top.path == "cafe/extracao.md"
    assert "60 g de café por litro" in top.text


async def test_hits_are_ranked_from_one_with_decreasing_similarity(indexed: AsyncSession) -> None:
    retrieval = await retrieve(indexed, FakeEmbedder(), "reserva de emergência", k=4)

    assert [hit.rank for hit in retrieval.hits] == [1, 2, 3, 4]
    scores = [hit.score for hit in retrieval.hits]
    assert scores == sorted(scores, reverse=True)
    assert all(-1.0 <= score <= 1.0 for score in scores)


async def test_retrieval_reports_how_long_each_step_took(indexed: AsyncSession) -> None:
    retrieval = await retrieve(indexed, FakeEmbedder(), "reranking", k=2)

    assert retrieval.embed_ms >= 0 and retrieval.search_ms >= 0
