"""What every retriever returns: a ranked passage and where it came from."""

from collections.abc import Mapping
from dataclasses import dataclass, field

from rag.ingest.markdown import HEADING_SEPARATOR, anchor


@dataclass(frozen=True)
class Hit:
    """A retrieved passage with where it came from and how it ranked."""

    chunk_id: int
    path: str
    title: str
    heading_path: str
    text: str
    rank: int
    score: float
    # Where each retriever placed it, by retriever name ("dense", "fts"), for the trace.
    ranks: Mapping[str, int] = field(default_factory=dict)

    @property
    def headings(self) -> list[str]:
        return self.heading_path.split(HEADING_SEPARATOR) if self.heading_path else []

    @property
    def source(self) -> str:
        """The passage's name in citations and in the golden set: ``path.md#heading``."""
        return f"{self.path}#{anchor(self.headings[-1])}" if self.headings else self.path
