# rag

Ask questions about my Markdown notes and get answers that cite the exact passage they came from. Built from scratch in async Python on PostgreSQL + pgvector, without a RAG framework, so every part (chunking, hybrid search, reranking, grounded generation, evaluation) is visible and measured.

> **Status:** Phase 1 (naive RAG): fixed-size chunks, vector search and cited answers from the CLI.

## How it works

```
INGESTION (worker)  notes .md → load → chunk by heading → contextualize (Claude) → embed (Ollama) → PostgreSQL
QUERY (API)         question → full-text search + vector search → RRF → cross-encoder rerank → Claude with citations → answer
```

- **Hybrid search:** Postgres full-text search finds exact terms; pgvector finds meaning. Reciprocal Rank Fusion merges the two rankings.
- **Reranking:** a local cross-encoder reorders the top 30 candidates and drops what is not relevant. When nothing is, the answer is "I couldn't find that in your notes", and no LLM call is made.
- **Grounded generation:** each passage goes to Claude as a `search_result` block, and the answer cites the block behind every sentence.
- **Evaluation first:** a hand-written set of 40 questions scores every phase on retrieval (hit@k, recall@k, MRR) and generation (faithfulness, correctness, citation precision, abstention). A technique that does not move the numbers does not stay.
- **Observable:** every query stores a per-stage trace (candidates, scores, timings, tokens, cost).

## Stack

Python 3.12 · `uv` · FastAPI (async) · PostgreSQL 17 + pgvector · SQLAlchemy 2.0 (asyncpg) · Alembic · Typer · Ollama (`qwen3-embedding:0.6b`) · `bge-reranker-v2-m3` · Claude API (`claude-opus-5-5`) · pytest · ruff · Docker Compose · GitHub Actions

## Getting started

Requires [uv](https://docs.astral.sh/uv/), Docker (or Podman), [Ollama](https://ollama.com) and access to the Anthropic API.

```bash
ollama pull qwen3-embedding:0.6b
ant auth login                  # or export ANTHROPIC_API_KEY
cp .env.example .env            # point RAG_CORPUS_PATHS at your notes
uv sync
docker compose up -d db
uv run alembic upgrade head

uv run rag ingest               # index new and changed notes
uv run rag search "what is RRF?" --trace
uv run rag ask "what is hybrid search?"
uv run rag eval --retrieval-only --golden evals/golden.example.jsonl
```

`.env.example` points at `examples/corpus/`, so everything above works before you index your own notes.

Later phases add `rag search --mode hybrid`, `rag worker`, and `docker compose up` for the API at http://127.0.0.1:8000/docs.

## Roadmap

| Phase | Deliverable | Concept |
|---|---|---|
| 0 | Foundation: Docker, Postgres + pgvector, Alembic, CI, golden set | Evaluate before building |
| 1 | Naive RAG with citations | Embeddings, similarity, retrieve-then-generate |
| 2 | Heading-based chunking | The cheapest lever |
| 3 | Hybrid search (full-text + RRF) | Exact words versus meaning |
| 4 | Reranking, HNSW recall | Recall first, precision second |
| 5 | Contextual retrieval | Per-chunk context with prompt caching |
| 6 | Async API, SSE streaming, job queue worker | Serving and observing RAG |
| 7 | RAG versus long context | When retrieval pays off |
| 8 | Beyond the basics | Only what the evaluation asks for (query rewriting, agentic multi-step RAG) |
| 9 | Optional: AWS with Terraform (RDS, ECS, SQS) | Infrastructure as code |

Details, acceptance criteria and research references: [`SPEC.md`](SPEC.md). Results per phase: `docs/experiments.md`.

An interactive map of the pipeline and the plan, in Portuguese: [`docs/mapa/index.html`](docs/mapa/index.html). Per-phase lessons, also in Portuguese, live in `docs/licoes/`.

## Privacy

The code is public; the notes are not. Notes, the real evaluation questions and results, `.env` and `.ragignore` stay out of git, and the index lives only in the local database. Tests use a small sample corpus in `examples/corpus/`.

Embeddings and reranking run locally. Retrieved passages are sent to the Anthropic API for generation and contextualization; folders that must not leave the machine go in `.ragignore`.

## For coding agents

Working rules are in [`AGENTS.md`](AGENTS.md). Claude Code reads [`CLAUDE.md`](CLAUDE.md), which imports it.
