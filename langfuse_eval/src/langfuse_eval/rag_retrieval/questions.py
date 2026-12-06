"""The committed retrieval question file: its schema, its loader and its Langfuse dataset items.

Gold is page and section spans, never chunk ids. An ``unanswerable`` question has no gold, and
every other type needs at least one gold span. Unknown keys are refused (``extra="forbid"``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from langfuse_eval.rag_retrieval.metrics import GoldSpan

DATASET_NAME = "simxai/rag-retrieval"
ITEM_ID_PREFIX = "rag-retrieval-"
PACKAGE_ROOT = Path(__file__).resolve().parents[3]
"""The ``langfuse_eval`` project directory (holds ``rag_retrieval/``, the data)."""
FIXTURE_QUESTIONS = PACKAGE_ROOT / "rag_retrieval" / "fixture" / "questions.yaml"
QuestionType = Literal["factual", "table", "multi_section", "cross_document", "unanswerable"]


class GoldSpanModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document: str = Field(min_length=1)
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    section_prefix: str | None = None

    @model_validator(mode="after")
    def _has_a_location(self) -> GoldSpanModel:
        if self.page_start is None and self.page_end is not None:
            raise ValueError("page_end needs page_start")
        if self.page_start is None and not self.section_prefix:
            raise ValueError("a gold span needs pages, a section_prefix, or both")
        if (
            self.page_start is not None
            and self.page_end is not None
            and self.page_end < self.page_start
        ):
            raise ValueError("page_end is before page_start")
        return self

    def to_span(self) -> GoldSpan:
        return GoldSpan(
            document=self.document,
            page_start=self.page_start,
            page_end=self.page_end,
            section_prefix=self.section_prefix,
        )


class EvidenceQuote(BaseModel):
    """A verbatim passage of a document that answers the question (issue #255 drafts only)."""

    model_config = ConfigDict(extra="forbid")

    document: str = Field(min_length=1)
    quote: str = Field(min_length=1)


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    question: str = Field(min_length=3)
    type: QuestionType
    gold: list[GoldSpanModel] = Field(default_factory=list)
    evidence: list[EvidenceQuote] = Field(default_factory=list)
    drafted_by: str | None = None
    verified: bool = False
    reference: str | None = None
    """The benchmark's gold answer (MMDocRAG short answer). Generation scoring only, never a
    retrieval gold. Absent on the drafted corpus questions."""

    @model_validator(mode="after")
    def _gold_matches_type(self) -> Question:
        if self.type == "unanswerable" and self.gold:
            raise ValueError("an unanswerable question has no gold spans")
        if self.type != "unanswerable" and not self.gold:
            raise ValueError(f"a {self.type} question needs at least one gold span")
        return self

    @property
    def answerable(self) -> bool:
        return self.type != "unanswerable"


class QuestionFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    questions: list[Question]

    @model_validator(mode="after")
    def _ids_are_unique(self) -> QuestionFile:
        seen: set[str] = set()
        for question in self.questions:
            if question.id in seen:
                raise ValueError(f"duplicate question id {question.id!r}")
            seen.add(question.id)
        return self


def load_questions(path: Path) -> list[Question]:
    """Read and validate a YAML or JSON question file (a top-level ``questions`` list)."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        raw = {"questions": raw}
    return QuestionFile.model_validate(raw).questions


def item_id(question_id: str) -> str:
    """Dataset item ids are unique across the whole Langfuse project, so they carry a prefix."""
    return ITEM_ID_PREFIX + question_id


def dataset_item(question: Question) -> dict[str, Any]:
    return {
        "id": item_id(question.id),
        "input": {"question": question.question, "type": question.type},
        "expected_output": {
            "answerable": question.answerable,
            "gold": [gold.model_dump(mode="json") for gold in question.gold],
        },
        "metadata": {
            "question_id": question.id,
            "type": question.type,
            "verified": question.verified,
        },
    }
