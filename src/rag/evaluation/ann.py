"""How close the HNSW index comes to the exact nearest-neighbour search.

HNSW is approximate: walking the graph can miss a true neighbour. Recall here is the
share of the exact top ``k`` that the index also returns, averaged over the queries.
Raising ``ef_search`` raises recall and costs time.
"""

from collections.abc import Sequence

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from rag.retrieve.dense import set_ef_search

NEAREST_IDS = text("""
    SELECT id FROM chunks
    WHERE embedding IS NOT NULL
    ORDER BY embedding <=> CAST(:vector AS vector)
    LIMIT :k
""")


async def hnsw_recall(
    session: AsyncSession, query_vectors: Sequence[list[float]], k: int, ef_search: int
) -> float:
    """Share of the exact top ``k`` neighbours that the HNSW index also finds."""
    await set_ef_search(session, ef_search)
    found = total = 0
    for vector in query_vectors:
        exact = await _nearest_ids(session, vector, k, use_index=False)
        approximate = await _nearest_ids(session, vector, k, use_index=True)
        found += len(exact & approximate)
        total += len(exact)
    return found / total if total else 1.0


async def _nearest_ids(
    session: AsyncSession, vector: list[float], k: int, use_index: bool
) -> set[int]:
    # The planner picks the plan; these settings force the one being measured.
    # SET LOCAL lasts until the end of the transaction, so both are set every time.
    index, scan = ("on", "off") if use_index else ("off", "on")
    await session.execute(text(f"SET LOCAL enable_indexscan = {index}"))
    await session.execute(text(f"SET LOCAL enable_seqscan = {scan}"))
    rows = await session.scalars(NEAREST_IDS, {"vector": str(vector), "k": k})
    return set(rows)
