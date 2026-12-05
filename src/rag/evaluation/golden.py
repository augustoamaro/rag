"""The golden question set: hand-written questions that score every phase.

Each line of a golden file is one JSON object. Answerable questions name the
passages that should be retrieved as ``path.md#heading``; unanswerable ones
name none, because the right answer is "not in the notes".
"""

import re
from enum import StrEnum
from pathlib import Path
from typing import Self

from pydantic import BaseModel, field_validator, model_validator

SOURCE_PATTERN = re.compile(r"^[^#]+\.md#[\w-]+$")


class QuestionType(StrEnum):
    """What a question tests, so results can be broken down by kind."""

    LOOKUP = "lookup"
    KEYWORD = "keyword"
    PARAPHRASE = "paraphrase"
    MULTI_HOP = "multi_hop"
    UNANSWERABLE = "unanswerable"


class GoldenQuestion(BaseModel):
    """One evaluation question with the sources that answer it."""

    id: str
    question: str
    type: QuestionType
    expected: list[str] = []
    reference: str | None = None

    @field_validator("expected")
    @classmethod
    def sources_point_to_headings(cls, sources: list[str]) -> list[str]:
        for source in sources:
            if not SOURCE_PATTERN.match(source):
                raise ValueError(f"expected source {source!r} must look like path.md#heading")
        return sources

    @model_validator(mode="after")
    def sources_match_question_type(self) -> Self:
        if self.type is QuestionType.UNANSWERABLE and self.expected:
            raise ValueError("an unanswerable question must not list expected sources")
        if self.type is not QuestionType.UNANSWERABLE and not self.expected:
            raise ValueError("an answerable question needs at least one expected source")
        return self


def load_golden_set(path: Path) -> list[GoldenQuestion]:
    """Read a JSONL golden file, validating every line and rejecting duplicate ids."""
    questions: list[GoldenQuestion] = []
    seen_ids: set[str] = set()

    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        question = GoldenQuestion.model_validate_json(line)
        if question.id in seen_ids:
            raise ValueError(f"duplicate question id {question.id!r} in {path}")
        seen_ids.add(question.id)
        questions.append(question)

    return questions
