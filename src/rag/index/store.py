"""Write notes and their chunks to Postgres.

These functions only stage changes on the session; the caller decides when to commit,
so one note is written in one transaction.
"""

import hashlib
from collections.abc import Iterable, Sequence
from datetime import datetime

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from rag.db.models import Chunk, Document
from rag.ingest.chunking import TextChunk
from rag.ingest.markdown import HEADING_SEPARATOR
from rag.ingest.notes import Note


async def document_hashes(session: AsyncSession) -> dict[str, str]:
    """Map every indexed path to the hash of the text it was indexed from."""
    rows = await session.execute(select(Document.path, Document.content_hash))
    return {path: content_hash for path, content_hash in rows}


async def save_document(
    session: AsyncSession,
    note: Note,
    modified_at: datetime,
    chunks: Sequence[TextChunk],
    embeddings: Sequence[list[float]],
) -> Document:
    """Store ``note`` and its chunks, replacing any earlier version at the same path."""
    if len(chunks) != len(embeddings):
        raise ValueError(f"{note.path}: {len(chunks)} chunks but {len(embeddings)} embeddings")

    await session.execute(delete(Document).where(Document.path == note.path))
    document = Document(
        path=note.path,
        title=note.title,
        content_hash=note.content_hash,
        frontmatter=note.frontmatter,
        tags=list(note.tags),
        links=list(note.links),
        modified_at=modified_at,
        chunks=[
            Chunk(
                position=chunk.position,
                heading_path=HEADING_SEPARATOR.join(chunk.heading_path),
                text=chunk.text,
                token_count=chunk.token_count,
                content_hash=hashlib.sha256(chunk.text.encode()).hexdigest(),
                embedding=embedding,
            )
            for chunk, embedding in zip(chunks, embeddings, strict=True)
        ],
    )
    session.add(document)
    await session.flush()
    return document


async def delete_documents(session: AsyncSession, paths: Iterable[str]) -> int:
    """Delete the documents at ``paths`` (their chunks cascade); return how many went."""
    result = await session.execute(delete(Document).where(Document.path.in_(list(paths))))
    return result.rowcount
