"""The retrieval pipeline: from a question to ranked passages, with a trace.

Three modes, so the evaluation can compare them on the same index:

- ``dense``: the chunks nearest to the question's embedding.
- ``fts``: the chunks that share the question's words (Postgres full-text search).
- ``hybrid``: both lists, ``search_candidates`` deep, merged by Reciprocal Rank Fusion.

With a reranker, the mode only gathers ``candidates``; the cross-encoder picks the
best ``k`` of them, and a best score under ``min_score`` means the notes don't
answer the question: the retrieval abstains.
"""

import asyncio
import time
from collections.abc import Awaitable
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession

from rag.config import SearchMode
from rag.index.embed import Embedder
from rag.retrieve.dense import DEFAULT_EF_SEARCH, vector_search
from rag.retrieve.fusion import reciprocal_rank_fusion
from rag.retrieve.hits import Hit
from rag.retrieve.lexical import keyword_search
from rag.retrieve.rerank import Reranker, rerank_hits


@dataclass(frozen=True)
class Retrieval:
    """The hits for one question, plus how long each step took, in milliseconds.

    ``abstained`` means the best hit scored under the reranker's minimum: the hits are
    kept for the trace, but they should not be used to answer.
    """

    question: str
    mode: SearchMode
    hits: list[Hit]
    timings: dict[str, float]
    abstained: bool = False


async def retrieve(
    session: AsyncSession,
    embedder: Embedder,
    question: str,
    k: int,
    mode: SearchMode = "hybrid",
    candidates: int = 30,
    reranker: Reranker | None = None,
    min_score: float = 0.0,
    ef_search: int = DEFAULT_EF_SEARCH,
) -> Retrieval:
    """Return the ``k`` best chunks for ``question`` in the given ``mode``, best first."""
    timings: dict[str, float] = {}
    depth = max(candidates, k) if reranker or mode == "hybrid" else k
    hits = await _search(session, embedder, question, mode, depth, ef_search, timings)

    if reranker is None:
        return Retrieval(question=question, mode=mode, hits=hits[:k], timings=timings)

    passages = [_with_headings(hit) for hit in hits]
    scores = await _timed(timings, "rerank", reranker.score(question, passages))
    best = rerank_hits(hits, scores, k)
    abstained = not best or best[0].score < min_score
    return Retrieval(question, mode, best, timings, abstained=abstained)


async def _search(
    session: AsyncSession,
    embedder: Embedder,
    question: str,
    mode: SearchMode,
    depth: int,
    ef_search: int,
    timings: dict[str, float],
) -> list[Hit]:
    """The first ``depth`` hits of one retriever, or of both fused."""
    if mode == "fts":
        return await _timed(timings, "fts", keyword_search(session, question, depth))
    if mode == "dense":
        vector = await _timed(timings, "embed", embedder.embed_query(question))
        return await _timed(timings, "dense", vector_search(session, vector, depth, ef_search))

    # Keyword search runs in Postgres while Ollama embeds the question. The session
    # still sees one query at a time: the embedding is an HTTP call, not SQL.
    vector, keyword_hits = await asyncio.gather(
        _timed(timings, "embed", embedder.embed_query(question)),
        _timed(timings, "fts", keyword_search(session, question, depth)),
    )
    vector_hits = await _timed(timings, "dense", vector_search(session, vector, depth, ef_search))
    started = time.perf_counter()
    fused = reciprocal_rank_fusion({"dense": vector_hits, "fts": keyword_hits}, depth)
    timings["fusion"] = (time.perf_counter() - started) * 1000
    return fused


def _with_headings(hit: Hit) -> str:
    """What the reranker reads: the chunk under its chain of headings.

    A section heading alone ("Quanto guardar") is ambiguous; the chain says what it is
    about ("Reserva de emergência > Quanto guardar").
    """
    return f"{hit.heading_path}\n\n{hit.text}" if hit.heading_path else hit.text


async def _timed[T](timings: dict[str, float], step: str, work: Awaitable[T]) -> T:
    started = time.perf_counter()
    result = await work
    timings[step] = (time.perf_counter() - started) * 1000
    return result
