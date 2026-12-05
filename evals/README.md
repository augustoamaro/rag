# Evaluation data

`golden.example.jsonl` shows the format with questions about `examples/corpus/`. The real set, about my own notes, lives in `evals/private/golden.jsonl`, which git ignores.

One JSON object per line:

| Field | Meaning |
|---|---|
| `id` | Unique within the file. |
| `question` | Asked as written. |
| `type` | `lookup`, `keyword`, `paraphrase`, `multi_hop` or `unanswerable` (see `SPEC.md` §6). |
| `expected` | Passages that answer it, as `path.md#heading-slug`, relative to the corpus root. Empty for `unanswerable`. |
| `reference` | A short correct answer, used by the correctness judge. |

The schema lives in `src/rag/evaluation/golden.py`.
