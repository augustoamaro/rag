"""Dense retrieval: the passages whose embeddings are closest to the question's.

Without a vector index (that comes in Phase 4) Postgres compares the question with
every chunk. That is an exact search, and at a few thousand chunks it takes milliseconds.
"""

import time
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from rag.db.models import Chunk, Document
from rag.index.embed import Embedder
from rag.ingest.markdown import HEADING_SEPARATOR, anchor


@dataclass(frozen=True)
class Hit:
    """A retrieved passage with where it came from and how it ranked."""

    chunk_id: int
    path: str
    title: str
    heading_path: str
    text: str
    rank: int
    score: float

    @property
    def headings(self) -> list[str]:
        return self.heading_path.split(HEADING_SEPARATOR) if self.heading_path else []

    @property
    def source(self) -> str:
        """The passage's name in citations and in the golden set: ``path.md#heading``."""
        return f"{self.path}#{anchor(self.headings[-1])}" if self.headings else self.path


@dataclass(frozen=True)
class Retrieval:
    """The hits for one question, plus the trace of how they were found."""

    question: str
    hits: list[Hit]
    embed_ms: float
    search_ms: float


async def retrieve(session: AsyncSession, embedder: Embedder, question: str, k: int) -> Retrieval:
    """Return the ``k`` chunks most similar to ``question``, best first."""
    started = time.perf_counter()
    query_vector = await embedder.embed_query(question)
    embedded = time.perf_counter()
    hits = await _nearest_chunks(session, query_vector, k)
    searched = time.perf_counter()

    return Retrieval(
        question=question,
        hits=hits,
        embed_ms=(embedded - started) * 1000,
        search_ms=(searched - embedded) * 1000,
    )


async def _nearest_chunks(session: AsyncSession, query_vector: list[float], k: int) -> list[Hit]:
    # pgvector's <=> operator: cosine distance, 0 for the same direction, 2 for opposite.
    distance = Chunk.embedding.cosine_distance(query_vector)
    rows = await session.execute(
        select(Chunk, Document.path, Document.title, distance.label("distance"))
        .join(Document)
        .where(Chunk.embedding.is_not(None))
        .order_by(distance)
        .limit(k)
    )
    return [
        Hit(
            chunk_id=chunk.id,
            path=path,
            title=title,
            heading_path=chunk.heading_path,
            text=chunk.text,
            rank=rank,
            score=1 - distance_value,  # cosine similarity
        )
        for rank, (chunk, path, title, distance_value) in enumerate(rows, start=1)
    ]
