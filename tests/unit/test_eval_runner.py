"""Scoring a golden set against a search function."""

import pytest

from rag.evaluation.golden import GoldenQuestion, QuestionType
from rag.evaluation.runner import evaluate_retrieval
from rag.retrieve.hits import Hit
from rag.retrieve.pipeline import Retrieval


def _hit(rank: int, path: str, heading: str) -> Hit:
    return Hit(rank, path, "Nota", f"Nota > {heading}", "texto", rank, 1 - rank / 10)


RESULTS = {
    "proporção?": [_hit(1, "cafe/extracao.md", "Proporção")],
    "amargo?": [_hit(1, "corrida/treino.md", "Descanso"), _hit(2, "cafe/extracao.md", "Amargor")],
    "rrf?": [_hit(1, "corrida/treino.md", "Descanso")],
}


ABSTAINS = {"capital?", "rrf?"}  # one right refusal, one wrong one


async def _search(question: str, k: int) -> Retrieval:
    hits = RESULTS.get(question, [])[:k]
    return Retrieval(question, "dense", hits, {}, abstained=question in ABSTAINS)


def _question(id_: str, question: str, type_: QuestionType, *expected: str) -> GoldenQuestion:
    return GoldenQuestion(id=id_, question=question, type=type_, expected=list(expected))


QUESTIONS = [
    _question("q1", "proporção?", QuestionType.LOOKUP, "cafe/extracao.md#proporcao"),
    _question("q2", "amargo?", QuestionType.PARAPHRASE, "cafe/extracao.md#amargor"),
    _question("q3", "rrf?", QuestionType.KEYWORD, "ia/busca-hibrida.md#fusao-rrf"),
    _question("q4", "capital?", QuestionType.UNANSWERABLE),
]


async def test_overall_scores_average_the_answerable_questions() -> None:
    evaluation = await evaluate_retrieval(QUESTIONS, _search)

    assert evaluation.overall.count == 3
    assert evaluation.overall.hit_at_k == pytest.approx(2 / 3)
    assert evaluation.overall.mrr == pytest.approx((1 + 1 / 2 + 0) / 3)
    assert evaluation.skipped == 1


async def test_scores_are_broken_down_by_question_type() -> None:
    evaluation = await evaluate_retrieval(QUESTIONS, _search)

    assert evaluation.by_type[QuestionType.KEYWORD].hit_at_k == 0.0
    assert evaluation.by_type[QuestionType.PARAPHRASE].mrr == pytest.approx(0.5)
    assert QuestionType.UNANSWERABLE not in evaluation.by_type


async def test_each_miss_is_listed_with_what_came_back_instead() -> None:
    evaluation = await evaluate_retrieval(QUESTIONS, _search)

    [miss] = [result for result in evaluation.results if not result.hit]
    assert miss.id == "q3"
    assert miss.retrieved[0] == "corrida/treino.md#descanso"


async def test_abstention_is_counted_on_both_kinds_of_question() -> None:
    abstention = (await evaluate_retrieval(QUESTIONS, _search)).abstention

    assert (abstention.unanswerable, abstention.abstained_unanswerable) == (1, 1)
    assert (abstention.answerable, abstention.abstained_answerable) == (3, 1)


async def test_each_result_says_whether_retrieval_abstained() -> None:
    evaluation = await evaluate_retrieval(QUESTIONS, _search)

    assert [result.abstained for result in evaluation.results] == [False, False, True]
