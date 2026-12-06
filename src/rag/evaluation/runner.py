"""Run the golden set through retrieval and score it.

The search function is passed in, so the same runner scores every phase's retriever.
Unanswerable questions have no right passage, so retrieval metrics skip them. They
count for abstention: with a reranker, retrieval can refuse before Claude is called,
and that refusal should come on unanswerable questions, not on answerable ones.
"""

from collections import defaultdict
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from statistics import mean

from rag.evaluation.golden import GoldenQuestion, QuestionType
from rag.evaluation.metrics import covered_sources, hit_at_k, recall_at_k, reciprocal_rank
from rag.retrieve.pipeline import Retrieval

Search = Callable[[str, int], Awaitable[Retrieval]]

HIT_K = 6  # passages that reach Claude
DEPTH = 10  # how deep recall and MRR look


@dataclass(frozen=True)
class QuestionResult:
    """One question's scores and the sources that came back, best first."""

    id: str
    type: QuestionType
    expected: list[str]
    retrieved: list[str]
    hit: float
    recall: float
    reciprocal_rank: float
    abstained: bool = False


@dataclass(frozen=True)
class Scores:
    """Averages over a group of questions."""

    count: int
    hit_at_k: float
    recall: float
    mrr: float


@dataclass(frozen=True)
class Abstention:
    """How often retrieval refused: right on unanswerable questions, wrong on the rest."""

    unanswerable: int
    abstained_unanswerable: int
    answerable: int
    abstained_answerable: int


@dataclass(frozen=True)
class RetrievalEvaluation:
    results: list[QuestionResult]
    overall: Scores
    by_type: dict[QuestionType, Scores]
    skipped: int
    abstention: Abstention


async def evaluate_retrieval(
    questions: Sequence[GoldenQuestion], search: Search
) -> RetrievalEvaluation:
    """Score hit@6, recall@10 and MRR@10 for every answerable question."""
    answerable = [q for q in questions if q.type is not QuestionType.UNANSWERABLE]
    unanswerable = [q for q in questions if q.type is QuestionType.UNANSWERABLE]
    results = [await _score(question, search) for question in answerable]
    refused = [(await search(q.question, HIT_K)).abstained for q in unanswerable]

    groups: dict[QuestionType, list[QuestionResult]] = defaultdict(list)
    for result in results:
        groups[result.type].append(result)

    return RetrievalEvaluation(
        results=results,
        overall=_average(results),
        by_type={type_: _average(group) for type_, group in groups.items()},
        skipped=len(unanswerable),
        abstention=Abstention(
            unanswerable=len(unanswerable),
            abstained_unanswerable=sum(refused),
            answerable=len(results),
            abstained_answerable=sum(result.abstained for result in results),
        ),
    )


async def _score(question: GoldenQuestion, search: Search) -> QuestionResult:
    retrieval = await search(question.question, DEPTH)
    hits = retrieval.hits
    ranked = [covered_sources(hit) for hit in hits]
    expected = set(question.expected)
    return QuestionResult(
        id=question.id,
        type=question.type,
        expected=question.expected,
        retrieved=[hit.source for hit in hits],
        hit=hit_at_k(ranked, expected, HIT_K),
        recall=recall_at_k(ranked, expected, DEPTH),
        reciprocal_rank=reciprocal_rank(ranked, expected, DEPTH),
        abstained=retrieval.abstained,
    )


def _average(results: Sequence[QuestionResult]) -> Scores:
    if not results:
        return Scores(count=0, hit_at_k=0.0, recall=0.0, mrr=0.0)
    return Scores(
        count=len(results),
        hit_at_k=mean(r.hit for r in results),
        recall=mean(r.recall for r in results),
        mrr=mean(r.reciprocal_rank for r in results),
    )
