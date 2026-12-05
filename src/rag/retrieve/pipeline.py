"""The retrieval pipeline: from a question to ranked passages, with a trace.

Three modes, so the evaluation can compare them on the same index:

- ``dense``: the chunks nearest to the question's embedding.
- ``fts``: the chunks that share the question's words (Postgres full-text search).
- ``hybrid``: both lists, ``search_candidates`` deep, merged by Reciprocal Rank Fusion.
"""

import asyncio
import time
from collections.abc import Awaitable
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession

from rag.config import SearchMode
from rag.index.embed import Embedder
from rag.retrieve.dense import vector_search
from rag.retrieve.fusion import reciprocal_rank_fusion
from rag.retrieve.hits import Hit
from rag.retrieve.lexical import keyword_search


@dataclass(frozen=True)
class Retrieval:
    """The hits for one question, plus how long each step took, in milliseconds."""

    question: str
    mode: SearchMode
    hits: list[Hit]
    timings: dict[str, float]


async def retrieve(
    session: AsyncSession,
    embedder: Embedder,
    question: str,
    k: int,
    mode: SearchMode = "hybrid",
    candidates: int = 30,
) -> Retrieval:
    """Return the ``k`` best chunks for ``question`` in the given ``mode``, best first."""
    timings: dict[str, float] = {}

    if mode == "fts":
        hits = await _timed(timings, "fts", keyword_search(session, question, k))
    elif mode == "dense":
        vector = await _timed(timings, "embed", embedder.embed_query(question))
        hits = await _timed(timings, "dense", vector_search(session, vector, k))
    else:
        depth = max(candidates, k)
        # Keyword search runs in Postgres while Ollama embeds the question. The session
        # still sees one query at a time: the embedding is an HTTP call, not SQL.
        vector, keyword_hits = await asyncio.gather(
            _timed(timings, "embed", embedder.embed_query(question)),
            _timed(timings, "fts", keyword_search(session, question, depth)),
        )
        vector_hits = await _timed(timings, "dense", vector_search(session, vector, depth))
        started = time.perf_counter()
        hits = reciprocal_rank_fusion({"dense": vector_hits, "fts": keyword_hits}, k)
        timings["fusion"] = (time.perf_counter() - started) * 1000

    return Retrieval(question=question, mode=mode, hits=hits, timings=timings)


async def _timed[T](timings: dict[str, float], step: str, work: Awaitable[T]) -> T:
    started = time.perf_counter()
    result = await work
    timings[step] = (time.perf_counter() - started) * 1000
    return result
