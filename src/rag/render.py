"""Plain-text rendering for the CLI. Pure functions: data in, text out."""

from rag.generate.answer import Answer, Citation
from rag.ingest.pipeline import IngestReport
from rag.retrieve.dense import Retrieval

PREVIEW_CHARS = 160


def render_answer(answer: Answer) -> str:
    """The answer with ``[n]`` after each cited part, then the numbered sources."""
    numbers: dict[str, int] = {}
    first_citation: dict[str, Citation] = {}
    text = []
    for part in answer.parts:
        text.append(part.text)
        markers = []
        for citation in part.citations:
            if citation.source not in numbers:
                numbers[citation.source] = len(numbers) + 1
                first_citation[citation.source] = citation
            marker = f"[{numbers[citation.source]}]"
            if marker not in markers:
                markers.append(marker)
        if markers:
            text.append(" " + "".join(markers))

    lines = ["".join(text).strip()]
    if numbers:
        lines += ["", "Sources:"]
        lines += [
            f'[{number}] {source}: "{_one_line(first_citation[source].cited_text)}"'
            for source, number in numbers.items()
        ]
    return "\n".join(lines)


def render_hits(retrieval: Retrieval, trace: bool) -> str:
    """One block per hit: rank, cosine similarity, source and a one-line preview."""
    lines = []
    for hit in retrieval.hits:
        lines.append(f"{hit.rank}. {hit.score:.3f}  {hit.source}")
        lines.append(f"   {_one_line(hit.text)[:PREVIEW_CHARS]}")
    if trace:
        lines += [
            "",
            f"trace: embed {retrieval.embed_ms:.1f} ms, search {retrieval.search_ms:.1f} ms",
        ]
    return "\n".join(lines)


def render_ingest_report(report: IngestReport) -> str:
    """Counts first, then one line per note that could not be read."""
    lines = [
        f"added {len(report.added)}, updated {len(report.updated)}, "
        f"unchanged {report.unchanged}, deleted {len(report.deleted)}, "
        f"failed {len(report.failed)}"
    ]
    lines += [f"  skipped {error}" for error in report.failed.values()]
    return "\n".join(lines)


def _one_line(text: str) -> str:
    return " ".join(text.split())
