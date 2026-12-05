"""Incremental ingestion: bring the index in line with the notes on disk.

A note is re-embedded only when its text changed (its hash differs from the stored
one), each note is written in its own transaction, and notes gone from disk are
deleted. A note that cannot be parsed is reported and skipped; it does not stop the run.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from rag.index.embed import Embedder
from rag.index.store import delete_documents, document_hashes, save_document
from rag.ingest.chunking import TextChunk
from rag.ingest.discovery import find_notes
from rag.ingest.notes import Note, parse_note

Chunker = Callable[[str], list[TextChunk]]


@dataclass
class IngestReport:
    """What one ingestion run did, by note path."""

    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    unchanged: int = 0
    failed: dict[str, str] = field(default_factory=dict)


async def ingest(
    roots: Sequence[Path],
    session_factory: async_sessionmaker[AsyncSession],
    embedder: Embedder,
    chunker: Chunker,
    full: bool = False,
) -> IngestReport:
    """Index new and changed notes under ``roots`` and drop the ones that disappeared.

    With ``full``, every note is re-chunked and re-embedded, as needed after a change
    to the chunker or the embedding model.
    """
    report = IngestReport()
    sources = collect_sources(roots)
    async with session_factory() as session:
        stored = await document_hashes(session)

    for path, file in sources.items():
        try:
            note = parse_note(path, file.read_text(encoding="utf-8"))
        except UnicodeDecodeError:
            report.failed[path] = f"{path}: not UTF-8 text"
            continue
        except ValueError as error:  # parse errors already name the note
            report.failed[path] = str(error)
            continue

        if not full and stored.get(path) == note.content_hash:
            report.unchanged += 1
            continue

        await _index_note(session_factory, embedder, chunker, note, _modified_at(file))
        (report.updated if path in stored else report.added).append(path)

    report.deleted = sorted(set(stored) - set(sources))
    if report.deleted:
        async with session_factory() as session, session.begin():
            await delete_documents(session, report.deleted)
    return report


def collect_sources(roots: Sequence[Path]) -> dict[str, Path]:
    """Map each note's stored path (relative to its root) to its file on disk.

    Paths must be unique across roots; a clash is an error rather than a silent overwrite.
    A missing folder is an error too: read as "no notes", it would empty the index.
    """
    sources: dict[str, Path] = {}
    for root in roots:
        if not root.is_dir():
            raise FileNotFoundError(f"corpus folder {root} does not exist")
        for path in find_notes(root):
            if path in sources:
                raise ValueError(
                    f"{path} exists in two corpus folders ({sources[path].parent} and "
                    f"{root}); exclude one of them with .ragignore"
                )
            sources[path] = root / path
    return sources


async def _index_note(
    session_factory: async_sessionmaker[AsyncSession],
    embedder: Embedder,
    chunker: Chunker,
    note: Note,
    modified_at: datetime,
) -> None:
    chunks = chunker(note.body)
    embeddings = await embedder.embed_documents([chunk.text for chunk in chunks])
    async with session_factory() as session, session.begin():
        await save_document(session, note, modified_at, chunks, embeddings)


def _modified_at(file: Path) -> datetime:
    return datetime.fromtimestamp(file.stat().st_mtime, tz=UTC)
