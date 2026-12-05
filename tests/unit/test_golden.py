"""Tests for the golden question set schema and loader."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from rag.evaluation.golden import GoldenQuestion, QuestionType, load_golden_set

EXAMPLE_SET = Path(__file__).parents[2] / "evals" / "golden.example.jsonl"


def test_example_set_loads_and_covers_every_question_type() -> None:
    questions = load_golden_set(EXAMPLE_SET)

    assert {question.type for question in questions} == set(QuestionType)


def test_answerable_question_requires_an_expected_source() -> None:
    with pytest.raises(ValidationError, match="at least one expected source"):
        GoldenQuestion(id="q1", question="O que é RRF?", type="lookup", expected=[], reference="x")


def test_unanswerable_question_must_not_list_sources() -> None:
    with pytest.raises(ValidationError, match="must not list expected sources"):
        GoldenQuestion(
            id="q1",
            question="Qual a capital da Austrália?",
            type="unanswerable",
            expected=["ia/embeddings.md#limites"],
        )


def test_expected_source_must_point_to_a_heading() -> None:
    with pytest.raises(ValidationError, match=r"path\.md#heading"):
        GoldenQuestion(id="q1", question="?", type="lookup", expected=["ia/embeddings.md"])


def test_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    line = '{"id": "q1", "question": "?", "type": "unanswerable"}\n'
    golden_file = tmp_path / "golden.jsonl"
    golden_file.write_text(line * 2, encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate question id 'q1'"):
        load_golden_set(golden_file)
