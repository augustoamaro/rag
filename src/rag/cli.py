"""``rag``: the command-line interface.

Each command parses its arguments, calls the pipeline and prints the result. The work
itself lives in the ingest, retrieve and generate packages.
"""

import asyncio
from typing import Annotated

import typer

from rag.config import Settings
from rag.generate.answer import Answer
from rag.ingest.pipeline import IngestReport, ingest
from rag.render import render_answer, render_hits, render_ingest_report
from rag.retrieve.dense import Retrieval, retrieve
from rag.wiring import make_chunker, make_generator, open_services

app = typer.Typer(help="Retrieval-augmented generation over Markdown notes.", no_args_is_help=True)

TopK = Annotated[int | None, typer.Option("--k", help="How many passages to retrieve.")]
Trace = Annotated[bool, typer.Option(help="Show scores and the timing of each step.")]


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
def search_command(question: str, k: TopK = None, trace: Trace = False) -> None:
    """Show the passages retrieved for a question, without calling Claude."""
    settings = Settings()
    retrieval = asyncio.run(_retrieve(settings, question, k or settings.top_k))
    typer.echo(render_hits(retrieval, trace=trace))


@app.command("ask")
def ask_command(question: str, k: TopK = None, trace: Trace = False) -> None:
    """Answer a question from the notes, with citations."""
    settings = Settings()
    retrieval = asyncio.run(_retrieve(settings, question, k or settings.top_k))
    if not retrieval.hits:
        typer.echo("The index is empty. Run `rag ingest` first.", err=True)
        raise typer.Exit(1)

    answer = asyncio.run(make_generator(settings).answer(question, retrieval.hits))
    typer.echo(render_answer(answer))
    if trace:
        typer.echo("\n" + render_hits(retrieval, trace=True))
        typer.echo(_usage_line(answer))


async def _ingest(settings: Settings, full: bool) -> IngestReport:
    async with open_services(settings) as services:
        return await ingest(
            settings.corpus_paths,
            services.session_factory,
            services.embedder,
            make_chunker(settings),
            full=full,
        )


async def _retrieve(settings: Settings, question: str, k: int) -> Retrieval:
    async with open_services(settings) as services, services.session_factory() as session:
        return await retrieve(session, services.embedder, question, k)


def _usage_line(answer: Answer) -> str:
    return (
        f"generate {answer.latency_ms:.0f} ms, {answer.input_tokens} input and "
        f"{answer.output_tokens} output tokens, model {answer.model}, "
        f"stop {answer.stop_reason}"
    )
