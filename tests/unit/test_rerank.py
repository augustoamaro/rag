"""Reranking candidates with a cross-encoder's scores."""

from collections.abc import Sequence

import pytest

from rag.retrieve.hits import Hit
from rag.retrieve.rerank import CrossEncoderReranker, rerank_hits


def _hits(count: int) -> list[Hit]:
    return [
        Hit(
            chunk_id=i,
            path=f"n{i}.md",
            title="",
            heading_path="",
            text=f"texto {i}",
            rank=i,
            score=1.0 / i,
            ranks={"dense": i},
        )
        for i in range(1, count + 1)
    ]


def test_hits_are_reordered_by_the_reranker_score() -> None:
    reranked = rerank_hits(_hits(3), [0.1, 0.9, 0.5], k=3)

    assert [hit.chunk_id for hit in reranked] == [2, 3, 1]
    assert [hit.score for hit in reranked] == [0.9, 0.5, 0.1]
    assert [hit.rank for hit in reranked] == [1, 2, 3]


def test_reranked_hits_keep_where_the_retrievers_placed_them() -> None:
    reranked = rerank_hits(_hits(3), [0.1, 0.9, 0.5], k=1)

    assert reranked[0].ranks == {"dense": 2}


def test_only_the_best_k_are_kept() -> None:
    assert len(rerank_hits(_hits(5), [0.5] * 5, k=2)) == 2


def test_ties_keep_the_retrievers_order() -> None:
    reranked = rerank_hits(_hits(3), [0.5, 0.5, 0.5], k=3)

    assert [hit.chunk_id for hit in reranked] == [1, 2, 3]


def test_every_hit_needs_a_score() -> None:
    with pytest.raises(ValueError, match="3 hits but 2 scores"):
        rerank_hits(_hits(3), [0.5, 0.5], k=3)


class FakeCrossEncoder:
    def __init__(self) -> None:
        self.pairs: list[tuple[str, str]] = []

    def predict(self, inputs: Sequence[tuple[str, str]], batch_size: int) -> Sequence[float]:
        self.pairs = list(inputs)
        return [float(len(passage)) for _, passage in inputs]


async def test_cross_encoder_scores_each_question_and_passage_pair() -> None:
    model = FakeCrossEncoder()

    scores = await CrossEncoderReranker(model).score("pergunta", ["um", "três"])

    assert model.pairs == [("pergunta", "um"), ("pergunta", "três")]
    assert scores == [2.0, 4.0]


async def test_no_passages_means_no_model_call() -> None:
    model = FakeCrossEncoder()

    assert await CrossEncoderReranker(model).score("pergunta", []) == []
    assert model.pairs == []
