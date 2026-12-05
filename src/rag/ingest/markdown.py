"""Markdown headings: where they are and how they become anchors.

An anchor is how a passage is named in citations and in the golden set:
``cafe/extracao.md#fusao-rrf``.
"""

import re
import unicodedata
from dataclasses import dataclass

# How a chunk's chain of headings is stored and shown: "Extração do café > Amargor".
HEADING_SEPARATOR = " > "

HEADING = re.compile(r"^(#{1,6}) +(.+?)[ \t]*#*[ \t]*$")
CODE_FENCE = re.compile(r"^(```|~~~)")


@dataclass(frozen=True)
class Heading:
    """A heading line: its level (1 for ``#``), its text and where it starts in the body."""

    level: int
    text: str
    offset: int


def anchor(heading: str) -> str:
    """Turn a heading into its anchor: ASCII, lowercase, words joined by hyphens."""
    ascii_text = (
        unicodedata.normalize("NFKD", heading).encode("ascii", "ignore").decode("ascii").lower()
    )
    return re.sub(r"[^a-z0-9]+", "-", ascii_text).strip("-")


def find_headings(body: str) -> list[Heading]:
    """List the headings of ``body`` in order, ignoring ``#`` lines inside code fences."""
    headings = []
    in_fence = False
    offset = 0
    for line in body.splitlines(keepends=True):
        if CODE_FENCE.match(line):
            in_fence = not in_fence
        elif not in_fence and (match := HEADING.match(line.rstrip("\n"))):
            headings.append(Heading(level=len(match.group(1)), text=match.group(2), offset=offset))
        offset += len(line)
    return headings


def split_code_fences(body: str) -> list[tuple[str, bool]]:
    """Cut ``body`` into consecutive pieces, each flagged ``True`` if it is fenced code.

    Joining the pieces gives ``body`` back, so a caller can rewrite only the prose.
    """
    pieces: list[tuple[str, bool]] = []
    in_fence = False
    for line in body.splitlines(keepends=True):
        opens_or_closes = CODE_FENCE.match(line) is not None
        is_code = in_fence or opens_or_closes
        if pieces and pieces[-1][1] == is_code:
            pieces[-1] = (pieces[-1][0] + line, is_code)
        else:
            pieces.append((line, is_code))
        if opens_or_closes:
            in_fence = not in_fence
    return pieces


def heading_path_at(headings: list[Heading], offset: int) -> list[str]:
    """The chain of headings that encloses ``offset``, from the outermost to the innermost."""
    path: list[Heading] = []
    for heading in headings:
        if heading.offset > offset:
            break
        while path and path[-1].level >= heading.level:
            path.pop()
        path.append(heading)
    return [heading.text for heading in path]
