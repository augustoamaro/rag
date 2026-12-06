"""Dense retrieval: the passages whose embeddings are closest to the question's.

An HNSW index answers these queries approximately (migration 0004). On a small index
Postgres may still prefer the exact scan, which is cheaper there; both give the same order.
"""

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from rag.db.models import Chunk, Document
from rag.retrieve.hits import Hit

# How many neighbours HNSW keeps while walking the graph (pgvector's default: 40).
# The index never returns more than this, so it is raised to k when k is larger.
DEFAULT_EF_SEARCH = 40


async def vector_search(
    session: AsyncSession, query_vector: list[float], k: int, ef_search: int = DEFAULT_EF_SEARCH
) -> list[Hit]:
    """Return the ``k`` chunks closest to ``query_vector``, scored by cosine similarity."""
    await set_ef_search(session, max(ef_search, k))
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


async def set_ef_search(session: AsyncSession, value: int) -> None:
    """Set ``hnsw.ef_search`` for the rest of the current transaction."""
    # SET cannot take a bound parameter; set_config can. True means "local".
    await session.execute(
        text("SELECT set_config('hnsw.ef_search', :value, true)"), {"value": str(value)}
    )
