"""``rag``: the command-line interface.

Each command parses its arguments, calls the pipeline and prints the result. The work
itself lives in the ingest, retrieve and generate packages.
"""

import asyncio
from pathlib import Path
from typing import Annotated

import typer
from sqlalchemy.ext.asyncio import AsyncSession

from rag.config import SearchMode, Settings
from rag.evaluation.ann import hnsw_recall as measure_hnsw_recall
from rag.evaluation.golden import load_golden_set
from rag.evaluation.runner import RetrievalEvaluation, evaluate_retrieval
from rag.generate.answer import Answer
from rag.ingest.pipeline import IngestReport, ingest
from rag.render import render_answer, render_evaluation, render_hits, render_ingest_report
from rag.retrieve.pipeline import Retrieval, retrieve
from rag.retrieve.rerank import Reranker
from rag.wiring import Services, make_chunker, make_generator, make_reranker, open_services

app = typer.Typer(help="Retrieval-augmented generation over Markdown notes.", no_args_is_help=True)

TopK = Annotated[int | None, typer.Option("--k", help="How many passages to retrieve.")]
Trace = Annotated[bool, typer.Option(help="Show scores and the timing of each step.")]
Mode = Annotated[
    SearchMode | None,
    typer.Option(help="dense (vectors), fts (words) or hybrid (both). Default: RAG_SEARCH_MODE."),
]
Rerank = Annotated[
    bool | None,
    typer.Option(
        "--rerank/--no-rerank", help="Reorder with the cross-encoder. Default: RAG_RERANK."
    ),
]

NOT_FOUND = "I couldn't find that in your notes."

PRIVATE_GOLDEN_SET = Path("evals/private/golden.jsonl")


@app.command("ingest")
def ingest_command(
    full: Annotated[bool, typer.Option(help="Re-embed every note, changed or not.")] = False,
) -> None:
    """Index new and changed notes and drop the ones deleted from disk."""
    settings = Settings()
    if not settings.corpus_paths:
        typer.echo("Set RAG_CORPUS_PATHS (in .env) to the folders of notes to index.", err=True)
        raise typer.Exit(1)
    typer.echo(render_ingest_report(asyncio.run(_ingest(settings, full))))


@app.command("search")
def search_command(
    question: str, k: TopK = None, mode: Mode = None, rerank: Rerank = None, trace: Trace = False
) -> None:
    """Show the passages retrieved for a question, without calling Claude."""
    settings = Settings()
    retrieval = asyncio.run(_retrieve(settings, question, k or settings.top_k, mode, rerank))
    typer.echo(render_hits(retrieval, trace=trace))


@app.command("ask")
def ask_command(
    question: str, k: TopK = None, mode: Mode = None, rerank: Rerank = None, trace: Trace = False
) -> None:
    """Answer a question from the notes, with citations."""
    settings = Settings()
    retrieval = asyncio.run(_retrieve(settings, question, k or settings.top_k, mode, rerank))
    if not retrieval.hits:
        typer.echo("The index is empty. Run `rag ingest` first.", err=True)
        raise typer.Exit(1)
    if retrieval.abstained:  # no passage answers it: don't pay Claude to say so
        typer.echo(NOT_FOUND)
        if trace:
            typer.echo("\n" + render_hits(retrieval, trace=True))
        return

    answer = asyncio.run(make_generator(settings).answer(question, retrieval.hits))
    typer.echo(render_answer(answer))
    if trace:
        typer.echo("\n" + render_hits(retrieval, trace=True))
        typer.echo(_usage_line(answer))


@app.command("eval")
def eval_command(
    golden: Annotated[Path, typer.Option(help="JSONL golden set.")] = PRIVATE_GOLDEN_SET,
    retrieval_only: Annotated[
        bool, typer.Option(help="Score retrieval only: free, no Claude calls.")
    ] = False,
    mode: Mode = None,
    rerank: Rerank = None,
    hnsw_recall: Annotated[
        bool, typer.Option(help="Also measure how much of the exact search HNSW finds.")
    ] = False,
) -> None:
    """Score the golden set: hit@6, recall@10 and MRR@10, overall and per question type."""
    if not retrieval_only:
        typer.echo(
            "Answer metrics need the Claude judge, which is not built yet. "
            "Run with --retrieval-only.",
            err=True,
        )
        raise typer.Exit(1)
    if not golden.exists():
        typer.echo(
            f"No golden set at {golden}. Write your questions in {PRIVATE_GOLDEN_SET} "
            "(format: evals/README.md) or pass --golden evals/golden.example.jsonl.",
            err=True,
        )
        raise typer.Exit(1)

    settings = Settings()
    evaluation = asyncio.run(_evaluate(settings, golden, mode, rerank))
    typer.echo(render_evaluation(evaluation))
    if hnsw_recall:
        recall = asyncio.run(_hnsw_recall(settings, golden))
        typer.echo(
            f"\nHNSW recall@{settings.search_candidates} against the exact scan: {recall:.3f} "
            f"(ef_search {settings.hnsw_ef_search})"
        )


async def _ingest(settings: Settings, full: bool) -> IngestReport:
    async with open_services(settings) as services:
        return await ingest(
            settings.corpus_paths,
            services.session_factory,
            services.embedder,
            make_chunker(settings),
            full=full,
        )


async def _retrieve(
    settings: Settings, question: str, k: int, mode: SearchMode | None, rerank: bool | None
) -> Retrieval:
    reranker = _reranker(settings, rerank)
    async with open_services(settings) as services, services.session_factory() as session:
        return await _search(settings, services, session, reranker, question, k, mode)


async def _evaluate(
    settings: Settings, golden: Path, mode: SearchMode | None, rerank: bool | None
) -> RetrievalEvaluation:
    questions = load_golden_set(golden)
    reranker = _reranker(settings, rerank)
    async with open_services(settings) as services, services.session_factory() as session:

        async def search(question: str, k: int) -> Retrieval:
            return await _search(settings, services, session, reranker, question, k, mode)

        return await evaluate_retrieval(questions, search)


async def _hnsw_recall(settings: Settings, golden: Path) -> float:
    """Measure the index on the golden questions, at the depth the reranker sees."""
    questions = load_golden_set(golden)
    async with open_services(settings) as services, services.session_factory() as session:
        vectors = [await services.embedder.embed_query(q.question) for q in questions]
        return await measure_hnsw_recall(
            session, vectors, k=settings.search_candidates, ef_search=settings.hnsw_ef_search
        )


def _reranker(settings: Settings, rerank: bool | None) -> Reranker | None:
    """The cross-encoder if this run reranks (the flag wins over RAG_RERANK)."""
    return make_reranker(settings) if (settings.rerank if rerank is None else rerank) else None


async def _search(
    settings: Settings,
    services: Services,
    session: AsyncSession,
    reranker: Reranker | None,
    question: str,
    k: int,
    mode: SearchMode | None,
) -> Retrieval:
    """Retrieve in ``mode``, or in the configured mode when none was given."""
    return await retrieve(
        session,
        services.embedder,
        question,
        k,
        mode=mode or settings.search_mode,
        candidates=settings.search_candidates,
        reranker=reranker,
        min_score=settings.rerank_min_score,
        ef_search=settings.hnsw_ef_search,
    )


def _usage_line(answer: Answer) -> str:
    return (
        f"generate {answer.latency_ms:.0f} ms, {answer.input_tokens} input and "
        f"{answer.output_tokens} output tokens, model {answer.model}, "
        f"stop {answer.stop_reason}"
    )
