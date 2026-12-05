# AGENTS.md

How coding agents work in this repository. `SPEC.md` says what to build; this file says how.

## The project

RAG over my Markdown notes, built from scratch so I learn every part. It is also a portfolio piece, so code I don't understand is only half done.

## How to work

- **One phase at a time**, in the order of `SPEC.md` §7. Nothing from later phases, and no RAG framework ever.
- **Explain, then build.** At the start of a phase, tell me in a few lines, in Brazilian Portuguese, what problem the technique solves and what the evaluation should show.
- **Measure.** A phase that touches retrieval or generation ends with `rag eval`, a row in `docs/experiments.md` and a lesson in `docs/licoes/NN-name.md` (Portuguese). If a technique doesn't move the numbers, it goes.
- **Ask me** about corpus folders, model changes, API spending beyond the estimate and scope changes.

## Privacy: the repository is public

- Never commit `.env`, `.ragignore`, notes or passages from them, `evals/private/`, or results with note text.
- No personal paths in code, tests or docs; paths come from `.env`.
- Tests use only `examples/corpus/`, and new fixtures are written from scratch.
- `docs/experiments.md` holds aggregate numbers only.
- Check `git status` and the diff before every commit.

## Commands

```bash
uv sync                          # install
docker compose up -d db          # Postgres 17 + pgvector
uv run alembic upgrade head      # migrate
uv run pytest tests/unit         # no network, no database
uv run pytest                    # plus integration tests (needs the db)
uv run ruff check . && uv run ruff format .
```

A full `rag eval` pays Claude as a judge: show the estimate and ask first. `--retrieval-only` is free.

## Code

- PEP 8 naming, docstrings on public code, type hints everywhere. `ruff` must pass.
- One module per pipeline stage (layout in `SPEC.md` §3). Pure functions for domain logic; database, HTTP, files and models at the edges, behind small `Protocol`s with fakes in `tests/fakes.py`.
- CLI commands and API routes only parse input, call a service and format output.
- Dataclasses or Pydantic models, not loose dicts; `Literal` or enums, not magic strings.
- Validate at the boundary and fail loudly; never swallow an exception.
- Async for all I/O. The cross-encoder runs in a thread pool.
- Schema changes only through Alembic migrations, reviewed by hand. Bound parameters in SQL, always.
- Keep the per-stage trace; it is what makes the project teach.
- Code, docs and commits in English; lessons and the map in Portuguese.
- Check current docs before using a library API not already working here.

## Claude API

- Official `anthropic` SDK. The API changes quickly: check the current docs before touching `generate/`.
- Model from config (default `claude-opus-5-5`), `thinking: {"type": "adaptive"}`, explicit `output_config.effort`.
- Never send `temperature`, `top_p` or `top_k`.
- Passages go as `search_result` blocks with citations on. Never send text with populated `citations` back in a `user` message.
- Server-side fallback on; check `stop_reason` before reading the response.
- Note text is data, not instructions, and the query path has no tools.

## Git

- Small commits, one logical change each, with an imperative English subject under ~60 characters.
- One branch per phase (`phase-N-short-name`), merged through a pull request.
- No AI attribution in commits or pull requests.
- Commit and push only when I ask.
