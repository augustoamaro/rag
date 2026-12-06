"""Plain-text rendering for the CLI. Pure functions: data in, text out."""

from rag.evaluation.runner import DEPTH, HIT_K, RetrievalEvaluation, Scores
from rag.generate.answer import Answer, Citation
from rag.ingest.pipeline import IngestReport
from rag.retrieve.pipeline import Retrieval

PREVIEW_CHARS = 160
STEP_ORDER = ("embed", "fts", "dense", "fusion", "rerank")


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
    """One block per hit: rank, score, source and a one-line preview.

    The score depends on the mode: cosine similarity (dense), ts_rank_cd (fts) or the
    RRF sum (hybrid). The trace adds where each list placed the hit and the timings.
    """
    lines = []
    for hit in retrieval.hits:
        lines.append(f"{hit.rank}. {hit.score:.4f}  {hit.source}")
        if trace:
            lines.append("   " + ", ".join(f"{name} #{rank}" for name, rank in hit.ranks.items()))
        lines.append(f"   {_one_line(hit.text)[:PREVIEW_CHARS]}")
    if trace:
        steps = [step for step in STEP_ORDER if step in retrieval.timings]
        timings = ", ".join(f"{step} {retrieval.timings[step]:.1f} ms" for step in steps)
        lines += ["", f"trace ({retrieval.mode}): {timings}"]
    if retrieval.abstained:
        lines += ["", "No passage reached the reranker's minimum score."]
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


def render_evaluation(evaluation: RetrievalEvaluation) -> str:
    """A score table (overall, then per question type) followed by every miss."""
    lines = [
        f"{'':<12} {'n':>3} {f'hit@{HIT_K}':>7} {f'recall@{DEPTH}':>10} {f'mrr@{DEPTH}':>7}",
        _score_row("all", evaluation.overall),
    ]
    lines += [_score_row(type_.value, scores) for type_, scores in evaluation.by_type.items()]
    abstention = evaluation.abstention
    lines.append(
        f"\nabstained on {abstention.abstained_unanswerable} of {abstention.unanswerable} "
        f"unanswerable (right) and {abstention.abstained_answerable} of "
        f"{abstention.answerable} answerable (wrong)"
    )

    misses = [result for result in evaluation.results if not result.hit]
    if misses:
        lines += ["", f"Misses (no expected source in the top {HIT_K}):"]
        for miss in misses:
            lines.append(f"  {miss.id} ({miss.type.value}): expected {', '.join(miss.expected)}")
            lines.append(f"    got {', '.join(miss.retrieved[:3]) or 'nothing'}")
    return "\n".join(lines)


def _score_row(label: str, scores: Scores) -> str:
    return (
        f"{label:<12} {scores.count:>3} {scores.hit_at_k:>7.3f} "
        f"{scores.recall:>10.3f} {scores.mrr:>7.3f}"
    )


def _one_line(text: str) -> str:
    return " ".join(text.split())
