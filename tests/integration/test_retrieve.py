"""The retrieval pipeline over the indexed example corpus, in each search mode."""

from collections.abc import AsyncIterator, Sequence
from functools import partial
from pathlib import Path

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from rag.ingest.chunking import chunk_fixed
from rag.ingest.pipeline import ingest
from rag.retrieve.pipeline import retrieve
from tests.fakes import FakeEmbedder

pytestmark = pytest.mark.integration

EXAMPLE_CORPUS = Path(__file__).parents[2] / "examples" / "corpus"


class NoEmbedder:
    """Fails if called: keyword search must not need the embedding model."""

    async def embed_query(self, text: str) -> list[float]:
        raise AssertionError("keyword search embedded the question")

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise AssertionError("keyword search embedded documents")


@pytest.fixture
async def indexed(
    session_factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[AsyncSession]:
    # Small chunks so each note yields several and the ranking has something to do.
    chunker = partial(chunk_fixed, size=40, overlap=5)
    await ingest([EXAMPLE_CORPUS], session_factory, FakeEmbedder(), chunker)
    async with session_factory() as session:
        yield session


async def test_dense_search_ranks_the_closest_passage_first(indexed: AsyncSession) -> None:
    retrieval = await retrieve(
        indexed, FakeEmbedder(), "proporção de café por litro de água no coado", k=3, mode="dense"
    )

    top = retrieval.hits[0]
    assert top.path == "cafe/extracao.md"
    assert "60 g de café por litro" in top.text


async def test_dense_hits_have_decreasing_similarity(indexed: AsyncSession) -> None:
    retrieval = await retrieve(indexed, FakeEmbedder(), "reserva de emergência", k=4, mode="dense")

    assert [hit.rank for hit in retrieval.hits] == [1, 2, 3, 4]
    assert [hit.ranks for hit in retrieval.hits] == [{"dense": rank} for rank in (1, 2, 3, 4)]
    scores = [hit.score for hit in retrieval.hits]
    assert scores == sorted(scores, reverse=True)


async def test_keyword_search_does_not_embed_the_question(indexed: AsyncSession) -> None:
    retrieval = await retrieve(indexed, NoEmbedder(), "Tesouro Selic", k=3, mode="fts")

    assert retrieval.hits[0].path == "financas/reserva.md"
    assert retrieval.hits[0].ranks == {"fts": 1}


async def test_hybrid_hits_carry_their_rank_in_both_lists(indexed: AsyncSession) -> None:
    retrieval = await retrieve(indexed, FakeEmbedder(), "Tesouro Selic", k=3, mode="hybrid")

    assert len(retrieval.hits) == 3
    assert retrieval.hits[0].path == "financas/reserva.md"
    assert retrieval.hits[0].ranks.keys() == {"dense", "fts", "rrf"}


async def test_each_mode_times_its_own_steps(indexed: AsyncSession) -> None:
    async def steps(mode: str) -> set[str]:
        retrieval = await retrieve(indexed, FakeEmbedder(), "reranking", k=2, mode=mode)
        assert all(ms >= 0 for ms in retrieval.timings.values())
        return set(retrieval.timings)

    assert await steps("dense") == {"embed", "dense"}
    assert await steps("fts") == {"fts"}
    assert await steps("hybrid") == {"embed", "dense", "fts", "fusion"}


class KeywordReranker:
    """Scores 1.0 for passages that contain ``word``, else 0.0."""

    def __init__(self, word: str) -> None:
        self.word = word
        self.passages: list[str] = []

    async def score(self, question: str, passages: Sequence[str]) -> list[float]:
        self.passages = list(passages)
        return [1.0 if self.word in passage else 0.0 for passage in passages]


async def test_the_reranker_decides_the_final_order(indexed: AsyncSession) -> None:
    retrieval = await retrieve(
        indexed,
        FakeEmbedder(),
        "moagem do café",
        k=2,
        mode="dense",
        reranker=KeywordReranker("Selic"),
    )

    top = retrieval.hits[0]
    assert "Selic" in top.text
    assert top.rank == 1 and top.score == 1.0
    assert top.ranks["dense"] > 1


async def test_the_reranker_sees_every_candidate_with_its_headings(indexed: AsyncSession) -> None:
    reranker = KeywordReranker("Selic")

    await retrieve(
        indexed, FakeEmbedder(), "café", k=2, mode="hybrid", candidates=5, reranker=reranker
    )

    assert len(reranker.passages) == 5
    assert all(passage.count("\n\n") >= 1 for passage in reranker.passages)


async def test_reranking_is_timed(indexed: AsyncSession) -> None:
    retrieval = await retrieve(
        indexed, FakeEmbedder(), "café", k=2, mode="dense", reranker=KeywordReranker("x")
    )

    assert set(retrieval.timings) == {"embed", "dense", "rerank"}


async def test_retrieval_abstains_when_no_passage_reaches_the_minimum(
    indexed: AsyncSession,
) -> None:
    retrieval = await retrieve(
        indexed,
        FakeEmbedder(),
        "capital da Mongólia",
        k=3,
        mode="dense",
        reranker=KeywordReranker("Mongólia"),
        min_score=0.5,
    )

    assert retrieval.abstained
    assert len(retrieval.hits) == 3  # kept for the trace


async def test_retrieval_answers_when_the_best_passage_reaches_the_minimum(
    indexed: AsyncSession,
) -> None:
    retrieval = await retrieve(
        indexed,
        FakeEmbedder(),
        "Tesouro Selic",
        k=3,
        mode="dense",
        reranker=KeywordReranker("Selic"),
        min_score=0.5,
    )

    assert not retrieval.abstained


async def test_without_a_reranker_retrieval_never_abstains(indexed: AsyncSession) -> None:
    retrieval = await retrieve(indexed, FakeEmbedder(), "capital da Mongólia", k=3, mode="dense")

    assert not retrieval.abstained
