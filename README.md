# rag

I ask questions about my own Markdown notes and get answers that cite the exact passage they came from.

I'm building it from scratch, in async Python on PostgreSQL + pgvector, without a RAG framework. Each technique (chunking, hybrid search, reranking, grounded generation) lands in its own phase and has to earn its place on an evaluation set.

> **Status:** Phase 3 of 9. Chunks follow the headings of each note, and search combines keywords with vectors.

![How it works: ingestion turns notes into vectors in PostgreSQL; a query embeds the question, finds the nearest chunks and asks Claude for a cited answer](docs/architecture.svg)

## How it works

There are two paths, and they meet in PostgreSQL.

**Ingestion** (`rag ingest`) reads each note, splits it into one chunk per section, turns every chunk into a vector with a local model, and saves it. Only notes that changed are processed again.

**Query** (`rag ask`) searches two ways at once: by the question's words, with Postgres full-text search, and by its meaning, with the vector from the same model. Reciprocal Rank Fusion merges both rankings and the best 6 chunks go to Claude, which answers only from them and cites the one behind each sentence.

The green tags in the figure are the next phases, each placed on the step it changes. The amber bracket is the evaluation: `rag eval` scores retrieval on a set of hand-written questions, for free, on every change.

```console
$ rag search "Tesouro Selic ou CDB?" --k 3 --trace
1. 0.0328  financas/reserva.md#reserva-de-emergencia
   dense #1, fts #1
   # Reserva de emergência ## Quanto guardar A reserva de emergência cobre de 6 a 12 meses de custo de vida e fica num investimento com liquidez diária, como Tesou
2. 0.0161  ia/busca-hibrida.md#busca-hibrida
   dense #2
   # Busca híbrida Combina busca por palavras com busca por vetores. Ver também embeddings e reranker. ## BM25 O BM25 pontua um trecho pelas palavras da pergunta q
3. 0.0159  ia/reranking.md#reranking
   dense #3
   # Reranking ## Cross-encoder O reranker lê a pergunta e o trecho juntos e dá uma nota de relevância. É lento demais para o corpus inteiro, então reordena só os

trace (hybrid): embed 48.5 ms, fts 7.4 ms, dense 10.6 ms, fusion 0.0 ms
```

That run is on the sample notes in `examples/corpus/`. The trace shows where each search placed every chunk: only the emergency-fund note has these words, so it tops both lists and wins the fusion. The other two came from vectors alone. Vector search ranks them close behind (cosine 0.37 against 0.42), even though neither says anything about Tesouro Selic. Telling those apart is what keyword search is for.

## Why it's built this way

- **No framework.** LangChain or LlamaIndex would hide the parts I want to understand. Every step is a small module I can read and test.
- **Measure first.** About 40 questions I wrote about my notes score each phase on retrieval (hit@6, recall@10, MRR) and, later, on the answer (faithfulness, citation precision, abstention). If a technique doesn't move the numbers, it doesn't stay.
- **Local where it can be.** Notes, vectors and embeddings stay on my machine. Only the passages used for an answer go to the Anthropic API.
- **Production-shaped.** Async SQLAlchemy, reviewed Alembic migrations, typed config, unit tests without network, integration tests against a real Postgres in CI.

## Run it

You need [uv](https://docs.astral.sh/uv/), Docker or Podman, [Ollama](https://ollama.com) and access to the Anthropic API.

```bash
ollama pull qwen3-embedding:0.6b
ant auth login                  # or export ANTHROPIC_API_KEY
cp .env.example .env            # it points at examples/corpus/ until you change it
uv sync
docker compose up -d db
uv run alembic upgrade head

uv run rag ingest               # index new and changed notes
uv run rag search "what is RRF?" --trace
uv run rag ask "what is hybrid search?"
uv run rag eval --retrieval-only --golden evals/golden.example.jsonl
```

To use your own notes, set `RAG_CORPUS_PATHS` in `.env` to one or more folders, separated by commas.

## Where it runs

![Where it runs: a VM on a Proxmox host runs the app, Ollama and Postgres in Docker Compose; only the passages used for an answer go to the Anthropic API](docs/deployment.svg)

At home it will run on one VM in my Proxmox server, with the same Docker Compose file as CI. Notes reach the VM through Syncthing or git, the API is reachable only from my home network, and Proxmox Backup Server takes a nightly snapshot. The API and worker containers come in Phase 6.

## Roadmap

| Phase | What changes | What it teaches | |
|---|---|---|---|
| 0 | Postgres + pgvector, migrations, CI, evaluation format | Evaluate before building | done |
| 1 | Fixed-size chunks, vector search, cited answers | Embeddings and retrieve-then-generate | done |
| 2 | Chunks that follow the note's headings | Chunking is the cheapest lever | done |
| 3 | Keyword search fused with vectors (RRF) | Exact words versus meaning | now |
| 4 | Cross-encoder reranker, HNSW index | Recall first, precision second | |
| 5 | A line of context added to every chunk | Contextual retrieval and prompt caching | |
| 6 | Async API with streaming, background worker | Serving and observing RAG | |
| 7 | The whole corpus in the prompt, compared | When retrieval pays off | |
| 8 | Only what the evaluation asks for | Query rewriting, agentic RAG | |
| 9 | Optional: AWS with Terraform | Infrastructure as code | |

## Documentation

- [`SPEC.md`](SPEC.md): the plan, with architecture, data model, evaluation and acceptance criteria for each phase.
- [`docs/experiments.md`](docs/experiments.md): the numbers after each phase.
- [`docs/licoes/`](docs/licoes/): what I learned in each phase, in Portuguese.
- [`docs/mapa/index.html`](docs/mapa/index.html): an interactive map of the pipeline, in Portuguese.
- [`AGENTS.md`](AGENTS.md): the rules coding agents follow here; Claude Code reads it through [`CLAUDE.md`](CLAUDE.md).

The figures are drawn by `scripts/draw_architecture.py`; run it again when a phase changes the picture.

## Privacy

The code is public; my notes are not. Notes, my real evaluation questions and their results, `.env` and `.ragignore` stay out of git, and the index lives only in the database. Tests use the sample notes in `examples/corpus/`.

Folders that must never leave my machine go in `.ragignore`, so they are never indexed or sent to the API.
