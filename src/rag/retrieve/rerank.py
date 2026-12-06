"""Reranking: a second, slower look at the candidates the retrievers found.

The embedding model encodes the question and each passage apart, so it can only
compare two summaries. A cross-encoder reads the question and the passage together,
one pair at a time, and judges whether the passage answers it. Too slow for the whole
corpus, fast enough for 30 candidates: retrievers bring recall, the reranker precision.
"""

import asyncio
from collections.abc import Sequence
from dataclasses import replace
from typing import Protocol

from rag.retrieve.hits import Hit


class Reranker(Protocol):
    """Scores how well each passage answers the question; higher is better."""

    async def score(self, question: str, passages: Sequence[str]) -> list[float]: ...


class PairScoringModel(Protocol):
    """The part of ``sentence_transformers.CrossEncoder`` this module uses."""

    def predict(self, inputs: Sequence[tuple[str, str]], batch_size: int) -> Sequence[float]: ...


class CrossEncoderReranker:
    """Runs a cross-encoder in a worker thread, so the event loop never blocks on it."""

    def __init__(self, model: PairScoringModel, batch_size: int = 16) -> None:
        self._model = model
        self._batch_size = batch_size

    async def score(self, question: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        pairs = [(question, passage) for passage in passages]
        scores = await asyncio.to_thread(self._model.predict, pairs, batch_size=self._batch_size)
        return [float(score) for score in scores]


def rerank_hits(hits: Sequence[Hit], scores: Sequence[float], k: int) -> list[Hit]:
    """Reorder ``hits`` by ``scores`` and keep the best ``k``, ranked from 1.

    Each hit's score becomes the reranker's; ``Hit.ranks`` still says where the
    retrievers had placed it. Equal scores keep the retrievers' order.
    """
    if len(hits) != len(scores):
        raise ValueError(f"{len(hits)} hits but {len(scores)} scores")
    order = sorted(range(len(hits)), key=lambda index: -scores[index])  # stable for ties
    return [
        replace(hits[index], rank=position, score=scores[index])
        for position, index in enumerate(order[:k], start=1)
    ]
