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
from rag.evaluation.golden import load_golden_set
from rag.evaluation.runner import RetrievalEvaluation, evaluate_retrieval
from rag.generate.answer import Answer
from rag.ingest.pipeline import IngestReport, ingest
from rag.render import render_answer, render_evaluation, render_hits, render_ingest_report
from rag.retrieve.hits import Hit
from rag.retrieve.pipeline import Retrieval, retrieve
from rag.wiring import Services, make_chunker, make_generator, open_services

app = typer.Typer(help="Retrieval-augmented generation over Markdown notes.", no_args_is_help=True)

TopK = Annotated[int | None, typer.Option("--k", help="How many passages to retrieve.")]
Trace = Annotated[bool, typer.Option(help="Show scores and the timing of each step.")]
Mode = Annotated[
    SearchMode | None,
    typer.Option(help="dense (vectors), fts (words) or hybrid (both). Default: RAG_SEARCH_MODE."),
]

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
def search_command(question: str, k: TopK = None, mode: Mode = None, trace: Trace = False) -> None:
    """Show the passages retrieved for a question, without calling Claude."""
    settings = Settings()
    retrieval = asyncio.run(_retrieve(settings, question, k or settings.top_k, mode))
    typer.echo(render_hits(retrieval, trace=trace))


@app.command("ask")
def ask_command(question: str, k: TopK = None, mode: Mode = None, trace: Trace = False) -> None:
    """Answer a question from the notes, with citations."""
    settings = Settings()
    retrieval = asyncio.run(_retrieve(settings, question, k or settings.top_k, mode))
    if not retrieval.hits:
        typer.echo("The index is empty. Run `rag ingest` first.", err=True)
        raise typer.Exit(1)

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

    evaluation = asyncio.run(_evaluate(Settings(), golden, mode))
    typer.echo(render_evaluation(evaluation))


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
    settings: Settings, question: str, k: int, mode: SearchMode | None
) -> Retrieval:
    async with open_services(settings) as services, services.session_factory() as session:
        return await _search(settings, services, session, question, k, mode)


async def _evaluate(
    settings: Settings, golden: Path, mode: SearchMode | None
) -> RetrievalEvaluation:
    questions = load_golden_set(golden)
    async with open_services(settings) as services, services.session_factory() as session:

        async def search(question: str, k: int) -> list[Hit]:
            return (await _search(settings, services, session, question, k, mode)).hits

        return await evaluate_retrieval(questions, search)


async def _search(
    settings: Settings,
    services: Services,
    session: AsyncSession,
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
    )


def _usage_line(answer: Answer) -> str:
    return (
        f"generate {answer.latency_ms:.0f} ms, {answer.input_tokens} input and "
        f"{answer.output_tokens} output tokens, model {answer.model}, "
        f"stop {answer.stop_reason}"
    )
