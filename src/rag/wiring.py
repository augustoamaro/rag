"""Composition root: the only place that builds real clients from settings.

Everything else receives its dependencies as arguments, so tests can pass fakes.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import partial

import ollama
from anthropic import AsyncAnthropic
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from rag.config import Settings
from rag.db.session import create_engine, create_session_factory
from rag.generate.answer import ClaudeGenerator
from rag.index.embed import Embedder, OllamaEmbedder
from rag.ingest.chunking import chunk_by_headings, chunk_fixed
from rag.ingest.pipeline import Chunker
from rag.retrieve.rerank import CrossEncoderReranker, Reranker


@dataclass(frozen=True)
class Services:
    """What the commands need: database sessions and the embedder."""

    session_factory: async_sessionmaker[AsyncSession]
    embedder: Embedder


@asynccontextmanager
async def open_services(settings: Settings) -> AsyncIterator[Services]:
    """Connect to Postgres and Ollama; close the connection pool on the way out."""
    engine = create_engine(str(settings.database_url))
    try:
        yield Services(
            session_factory=create_session_factory(engine),
            embedder=OllamaEmbedder(
                ollama.AsyncClient(host=settings.ollama_host), settings.embedding_model
            ),
        )
    finally:
        await engine.dispose()


def make_chunker(settings: Settings) -> Chunker:
    if settings.chunker == "fixed":
        return partial(
            chunk_fixed, size=settings.chunk_tokens, overlap=settings.chunk_overlap_tokens
        )
    return partial(
        chunk_by_headings,
        max_tokens=settings.section_max_tokens,
        min_tokens=settings.section_min_tokens,
    )


def make_reranker(settings: Settings) -> Reranker:
    """Load the cross-encoder; the first run downloads it (about 2 GB) to the HF cache."""
    # Imported here, not at the top: torch takes seconds to import, and only the
    # commands that rerank should pay for it.
    import torch
    from sentence_transformers import CrossEncoder

    # Sigmoid turns the model's logits into scores from 0 to 1, so the minimum score
    # reads as a probability-like cut-off instead of a raw logit.
    model = CrossEncoder(
        settings.reranker_model,
        activation_fn=torch.nn.Sigmoid(),
        max_length=settings.reranker_max_tokens,
    )
    return CrossEncoderReranker(model)


def make_generator(settings: Settings) -> ClaudeGenerator:
    # The SDK finds its own credentials: ANTHROPIC_API_KEY or an `ant auth login` profile.
    return ClaudeGenerator(
        AsyncAnthropic(),
        model=settings.generation_model,
        effort=settings.generation_effort,
        max_tokens=settings.max_answer_tokens,
    )
