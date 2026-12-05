"""Split a note's body into chunks: the passages that are embedded, searched and cited.

Phase 1 uses fixed-size windows with overlap. They ignore the note's structure on
purpose: this is the baseline that heading-aware chunking (Phase 2) must beat.
"""

import re
from dataclasses import dataclass

from rag.ingest.markdown import find_headings, heading_path_at

# An approximate token: a word or a single punctuation mark. Close enough to size
# chunks; the embedding model accepts far more than one chunk.
TOKEN = re.compile(r"\w+|[^\w\s]")


@dataclass(frozen=True)
class TextChunk:
    """A passage of a note, before it is embedded and stored."""

    position: int
    text: str
    heading_path: tuple[str, ...]
    token_count: int


def count_tokens(text: str) -> int:
    """Approximate token count of ``text``."""
    return sum(1 for _ in TOKEN.finditer(text))


def chunk_fixed(body: str, size: int, overlap: int) -> list[TextChunk]:
    """Cut ``body`` into windows of ``size`` tokens; consecutive windows share ``overlap``.

    The overlap keeps a sentence that falls on a boundary whole in at least one chunk.
    """
    if not 0 <= overlap < size:
        raise ValueError(f"overlap must be at least 0 and smaller than size, got {overlap}")

    tokens = list(TOKEN.finditer(body))
    headings = find_headings(body)
    chunks = []
    start = 0
    while start < len(tokens):
        window = tokens[start : start + size]
        first, last = window[0].start(), window[-1].end()
        chunks.append(
            TextChunk(
                position=len(chunks),
                text=body[first:last],
                heading_path=tuple(heading_path_at(headings, first)),
                token_count=len(window),
            )
        )
        if start + size >= len(tokens):
            break
        start += size - overlap
    return chunks
