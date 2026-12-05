"""Split a note's body into chunks: the passages that are embedded, searched and cited.

Two strategies, so the evaluation can compare them on the same code:

- ``chunk_fixed`` (Phase 1): fixed-size windows with overlap. It ignores the note's
  structure on purpose; it is the baseline.
- ``chunk_by_headings`` (Phase 2): one chunk per section, so a chunk talks about one
  thing and its heading path says what.
"""

import re
from dataclasses import dataclass, replace
from itertools import pairwise

from rag.ingest.markdown import HEADING, find_headings, heading_path_at

# An approximate token: a word or a single punctuation mark. Close enough to size
# chunks; the embedding model accepts far more than one chunk.
TOKEN = re.compile(r"\w+|[^\w\s]")

# Headings down to ### start a section; #### and below stay inside it.
SECTION_LEVEL = 3

# A long section is cut on blank lines, each piece repeating about this share of the last.
PARAGRAPH_OVERLAP = 0.15
PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n")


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


def chunk_by_headings(body: str, max_tokens: int, min_tokens: int) -> list[TextChunk]:
    """Cut ``body`` into one chunk per section.

    A section longer than ``max_tokens`` is split on paragraphs. A section shorter than
    ``min_tokens`` is joined to a neighbour in the same branch of headings, as long as
    the result still fits ``max_tokens``: a few lines alone make a weak vector.
    """
    pieces = [piece for section in _sections(body) for piece in _split_long(section, max_tokens)]
    merged = _merge_short(pieces, max_tokens, min_tokens)
    return [replace(chunk, position=position) for position, chunk in enumerate(merged)]


def _sections(body: str) -> list[TextChunk]:
    """The text from each section heading to the next, with the heading line included."""
    headings = [h for h in find_headings(body) if h.level <= SECTION_LEVEL]
    starts = [0, *(h.offset for h in headings), len(body)]
    sections = []
    for start, end in pairwise(starts):
        text = body[start:end].strip()
        if text:
            sections.append(_chunk(text, heading_path_at(headings, start)))
    return sections


def _split_long(section: TextChunk, max_tokens: int) -> list[TextChunk]:
    """Cut a section over ``max_tokens`` into pieces that each start with its heading.

    Repeating the heading keeps every piece self-describing, and a heading line is
    never left alone in a chunk of its own.
    """
    if section.token_count <= max_tokens:
        return [section]

    first_line, _, rest = section.text.partition("\n")
    if HEADING.match(first_line):
        heading, content = first_line, rest.strip()
    else:
        heading, content = "", section.text
    budget = max_tokens - count_tokens(heading)
    return [
        _chunk(f"{heading}\n\n{piece}" if heading else piece, section.heading_path)
        for piece in _pack_paragraphs(content, budget)
    ]


def _pack_paragraphs(text: str, max_tokens: int) -> list[str]:
    """Pack whole paragraphs into pieces of up to ``max_tokens``, overlapping a little.

    A piece repeats the last paragraphs of the one before when they fit in about 15% of
    the limit. A paragraph that alone exceeds the limit is cut into fixed windows.
    """
    overlap_budget = int(max_tokens * PARAGRAPH_OVERLAP)
    paragraphs = [
        window.text
        for paragraph in PARAGRAPH_BREAK.split(text)
        for window in chunk_fixed(paragraph, size=max_tokens, overlap=overlap_budget)
    ]

    pieces: list[list[str]] = [[]]
    for paragraph in paragraphs:
        current = pieces[-1]
        if current and _tokens([*current, paragraph]) > max_tokens:
            carried = _tail(current, overlap_budget)
            if _tokens([*carried, paragraph]) > max_tokens:
                carried = []
            pieces.append([*carried, paragraph])
        else:
            current.append(paragraph)
    return ["\n\n".join(piece) for piece in pieces]


def _merge_short(chunks: list[TextChunk], max_tokens: int, min_tokens: int) -> list[TextChunk]:
    """Join neighbours when either is under ``min_tokens`` and both share a parent.

    Reading in order, a short chunk joins the one before it when it can; otherwise the
    next chunk joins it. The joined chunk keeps the first one's heading path.
    """
    merged: list[TextChunk] = []
    for chunk in chunks:
        previous = merged[-1] if merged else None
        if (
            previous is not None
            and min(previous.token_count, chunk.token_count) < min_tokens
            and _same_parent(previous, chunk)
            and previous.token_count + chunk.token_count <= max_tokens
        ):
            merged[-1] = _chunk(f"{previous.text}\n\n{chunk.text}", previous.heading_path)
        else:
            merged.append(chunk)
    return merged


def _same_parent(first: TextChunk, second: TextChunk) -> bool:
    """True when ``second`` is a sibling of ``first``, or nested inside it."""
    parent = first.heading_path[:-1]
    return second.heading_path[: len(parent)] == parent


def _tail(paragraphs: list[str], budget: int) -> list[str]:
    """The last paragraphs of a window that fit in ``budget`` tokens, to repeat next."""
    tail: list[str] = []
    for paragraph in reversed(paragraphs):
        if _tokens([paragraph, *tail]) > budget:
            break
        tail.insert(0, paragraph)
    return tail


def _tokens(paragraphs: list[str]) -> int:
    return sum(count_tokens(paragraph) for paragraph in paragraphs)


def _chunk(text: str, heading_path: list[str] | tuple[str, ...]) -> TextChunk:
    """A chunk whose position is set once all chunks of the note are known."""
    return TextChunk(
        position=0, text=text, heading_path=tuple(heading_path), token_count=count_tokens(text)
    )
