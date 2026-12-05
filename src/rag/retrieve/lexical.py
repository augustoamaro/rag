"""Keyword retrieval: Postgres full-text search over the chunks.

Vectors match meaning; this matches the words themselves, which is what finds names,
acronyms and exact terms. Hand-written SQL on purpose: the query is the lesson.
"""

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from rag.retrieve.hits import Hit

# plainto_tsquery stems the question and drops stopwords, but joins the words with
# AND, so a chunk would need every word of the question. A question is not a keyword
# query: swapping & for | lets any word match, and ts_rank_cd puts chunks that hold
# more of them, closer together and in headings, first.
KEYWORD_SEARCH = text("""
    WITH query AS (
        SELECT replace(plainto_tsquery('pt_unaccent', :question)::text, '&', '|')::tsquery AS q
    )
    SELECT chunks.id, documents.path, documents.title, chunks.heading_path, chunks.text,
           ts_rank_cd(chunks.tsv, query.q) AS score
    FROM chunks
    JOIN documents ON documents.id = chunks.document_id
    CROSS JOIN query
    WHERE chunks.tsv @@ query.q
    ORDER BY score DESC, chunks.id
    LIMIT :k
""")


async def keyword_search(session: AsyncSession, question: str, k: int) -> list[Hit]:
    """Return up to ``k`` chunks that share words with ``question``, best first.

    The score is ``ts_rank_cd``: only comparable within one question, not across them.
    """
    rows = await session.execute(KEYWORD_SEARCH, {"question": question, "k": k})
    return [
        Hit(
            chunk_id=row.id,
            path=row.path,
            title=row.title,
            heading_path=row.heading_path,
            text=row.text,
            rank=rank,
            score=row.score,
            ranks={"fts": rank},
        )
        for rank, row in enumerate(rows, start=1)
    ]
