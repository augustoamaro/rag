"""Retrieval metrics: did the passages that answer the question come back, and how high?

Every function takes the ranked hits as the set of sources each one covers
(``path.md#heading``), best first, and the question's expected sources.
"""

from collections.abc import Sequence, Set

from rag.ingest.markdown import anchor, find_headings
from rag.retrieve.dense import Hit

Ranked = Sequence[Set[str]]


def covered_sources(hit: Hit) -> set[str]:
    """The sections a chunk contains: where it starts plus every heading inside it.

    A fixed-size chunk can span several sections; it counts as retrieving each of them.
    """
    inner = {f"{hit.path}#{anchor(heading.text)}" for heading in find_headings(hit.text)}
    return {hit.source} | inner


def hit_at_k(ranked: Ranked, expected: Set[str], k: int) -> float:
    """1.0 if any expected source is in the top ``k``, else 0.0."""
    return 1.0 if any(sources & expected for sources in ranked[:k]) else 0.0


def recall_at_k(ranked: Ranked, expected: Set[str], k: int) -> float:
    """Share of the expected sources found in the top ``k``."""
    found = set().union(*ranked[:k]) & expected
    return len(found) / len(expected)


def reciprocal_rank(ranked: Ranked, expected: Set[str], k: int) -> float:
    """1 / position of the first relevant hit in the top ``k``; 0.0 if there is none."""
    for position, sources in enumerate(ranked[:k], start=1):
        if sources & expected:
            return 1.0 / position
    return 0.0
