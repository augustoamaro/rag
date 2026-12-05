"""Dense retrieval: the passages whose embeddings are closest to the question's.

Without a vector index (that comes in Phase 4) Postgres compares the question with
every chunk. That is an exact search, and at a few thousand chunks it takes milliseconds.
"""

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from rag.db.models import Chunk, Document
from rag.retrieve.hits import Hit


async def vector_search(session: AsyncSession, query_vector: list[float], k: int) -> list[Hit]:
    """Return the ``k`` chunks closest to ``query_vector``, scored by cosine similarity."""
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
            ranks={"dense": rank},
        )
        for rank, (chunk, path, title, distance_value) in enumerate(rows, start=1)
    ]
