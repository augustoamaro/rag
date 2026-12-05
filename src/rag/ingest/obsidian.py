"""Obsidian syntax that should not reach the index as it is written.

``[[wikilinks]]`` become the words a reader sees, so the chunk reads like prose and
the link target is kept as metadata. Inline ``#tags`` are collected as metadata too.
Code fences are left untouched.
"""

import re

from rag.ingest.markdown import HEADING_SEPARATOR, split_code_fences

# [[target]], [[target|alias]] and the embed form ![[target]].
WIKILINK = re.compile(r"(?P<embed>!?)\[\[(?P<target>[^\[\]|]+)(?:\|(?P<alias>[^\[\]]+))?\]\]")

# Obsidian's rule: a tag follows a space or the start of a line and has at least one
# letter, so "#3", "C#" and "page#section" are not tags.
TAG = re.compile(r"(?<![^\s(])#(?P<tag>[\w/-]*[^\W\d_][\w/-]*)")


def replace_wikilinks(body: str) -> tuple[str, list[str]]:
    """Return ``body`` with wikilinks as plain text, and the notes they link to.

    ``[[note|alias]]`` reads as the alias, ``[[note#Heading]]`` as "note > Heading".
    Embeds (``![[image.png]]``) are dropped: they are not text of this note.
    """
    links: list[str] = []

    def plain_text(match: re.Match[str]) -> str:
        note, *sections = match["target"].strip().split("#")
        note = note.strip().removesuffix(".md")
        if match["embed"]:
            return ""
        if note and note not in links:
            links.append(note)
        if match["alias"]:
            return match["alias"].strip()
        # "^abc" sections are block ids, which mean nothing to a reader.
        parts = (part.strip() for part in [note, *sections])
        return HEADING_SEPARATOR.join(part for part in parts if part and not part.startswith("^"))

    pieces = [
        piece if is_code else WIKILINK.sub(plain_text, piece)
        for piece, is_code in split_code_fences(body)
    ]
    return "".join(pieces), links


def find_tags(body: str) -> list[str]:
    """The inline ``#tags`` of ``body``, without the ``#``, once each, in order."""
    tags: list[str] = []
    for piece, is_code in split_code_fences(body):
        if is_code:
            continue
        for match in TAG.finditer(piece):
            if match["tag"] not in tags:
                tags.append(match["tag"])
    return tags
