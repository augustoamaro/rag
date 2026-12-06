"""Application settings, read once from the environment or a ``.env`` file.

Every variable uses the ``RAG_`` prefix (``RAG_DATABASE_URL``, ``RAG_CORPUS_PATHS``...).
Invalid or missing values stop the program at startup, not halfway through a query.
"""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import PostgresDsn, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

Effort = Literal["low", "medium", "high", "xhigh", "max"]
ChunkerName = Literal["fixed", "headings"]
# dense: vectors only (Phase 1). fts: Postgres full-text only. hybrid: both, fused (Phase 3).
SearchMode = Literal["dense", "fts", "hybrid"]


class Settings(BaseSettings):
    """Configuration shared by the CLI, the API, the worker and migrations."""

    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    database_url: PostgresDsn

    # Comma-separated folders of Markdown notes. NoDecode keeps pydantic-settings
    # from expecting JSON, so the split below sees the raw string.
    corpus_paths: Annotated[list[Path], NoDecode] = []

    ollama_host: str = "http://localhost:11434"
    embedding_model: str = "qwen3-embedding:0.6b"

    generation_model: str = "claude-opus-5-5"
    generation_effort: Effort = "medium"
    max_answer_tokens: int = 4000

    # "headings" (Phase 2) cuts by section; "fixed" (Phase 1) stays for comparison.
    # Changing the chunker needs `rag ingest --full`: unchanged notes are skipped.
    chunker: ChunkerName = "headings"
    chunk_tokens: int = 500  # fixed
    chunk_overlap_tokens: int = 75  # fixed
    section_max_tokens: int = 800  # headings: longer sections are split on paragraphs
    section_min_tokens: int = 100  # headings: shorter sections join a neighbour
    top_k: int = 6
    search_mode: SearchMode = "hybrid"
    search_candidates: int = 30  # how many candidates the fusion and the reranker see
    # HNSW keeps this many neighbours while walking the graph: higher finds more of the
    # true nearest chunks and costs time. `rag eval --hnsw-recall` measures the trade.
    hnsw_ef_search: int = 40

    # A cross-encoder reorders the candidates (Phase 4). Under the minimum score (0 to 1)
    # the best passage is judged not to answer: `rag ask` says so without calling Claude.
    # Kept low on purpose: refusing an answerable question loses the answer, while letting
    # an unanswerable one through costs one call, and Claude is told to say it doesn't
    # know. Tune it with `rag eval --retrieval-only`, which counts abstentions.
    rerank: bool = True
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    # Each (question, passage) pair is cut to this many tokens. The model accepts 8192,
    # but cost grows with length: on a CPU, 30 pairs of 500 tokens take about 10 s.
    reranker_max_tokens: int = 512
    rerank_min_score: float = 0.02

    @field_validator("corpus_paths", mode="before")
    @classmethod
    def split_and_expand(cls, value: object) -> object:
        if isinstance(value, str):
            return [Path(part.strip()).expanduser() for part in value.split(",") if part.strip()]
        return value
