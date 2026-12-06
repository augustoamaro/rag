"""The HNSW index on chunk embeddings and how close it comes to the exact search."""

import random
import zlib
from collections.abc import AsyncIterator, Sequence
from functools import partial
from pathlib import Path

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from rag.db.models import EMBEDDING_DIMENSIONS
from rag.evaluation.ann import hnsw_recall
from rag.ingest.chunking import chunk_fixed
from rag.ingest.pipeline import ingest

pytestmark = pytest.mark.integration

EXAMPLE_CORPUS = Path(__file__).parents[2] / "examples" / "corpus"
QUESTIONS = ["proporção de café", "reserva de emergência", "o que é RRF", "treino leve"]


class RandomEmbedder:
    """Dense pseudo-random vectors, one per text.

    The bag-of-words fake leaves most chunks orthogonal to a question, all tied at
    distance 1, so "the exact top 10" would be an arbitrary pick among ties.
    """

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [_random_vector(text) for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        return _random_vector(text)


def _random_vector(text: str) -> list[float]:
    generator = random.Random(zlib.crc32(text.encode()))
    return [generator.gauss(0, 1) for _ in range(EMBEDDING_DIMENSIONS)]


@pytest.fixture
async def indexed(
    session_factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[AsyncSession]:
    chunker = partial(chunk_fixed, size=40, overlap=5)
    await ingest([EXAMPLE_CORPUS], session_factory, RandomEmbedder(), chunker)
    async with session_factory() as session:
        yield session


async def test_nearest_neighbour_queries_can_use_the_hnsw_index(indexed: AsyncSession) -> None:
    vector = await RandomEmbedder().embed_query("café")
    await indexed.execute(text("SET LOCAL enable_seqscan = off"))

    plan = await indexed.scalars(
        text("EXPLAIN SELECT id FROM chunks ORDER BY embedding <=> CAST(:v AS vector) LIMIT 5"),
        {"v": str(vector)},
    )

    assert "chunks_emb_hnsw" in "\n".join(plan)


async def test_on_a_small_corpus_hnsw_finds_what_the_exact_search_finds(
    indexed: AsyncSession,
) -> None:
    vectors = [await RandomEmbedder().embed_query(question) for question in QUESTIONS]

    recall = await hnsw_recall(indexed, vectors, k=10, ef_search=40)

    assert recall == 1.0
