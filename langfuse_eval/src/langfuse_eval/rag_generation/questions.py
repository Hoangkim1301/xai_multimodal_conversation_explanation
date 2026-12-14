"""The committed generation question file: its schema, loader and Langfuse dataset items.

A generation item is a plain agent conversation (one user turn) whose expected output says where
the answer should come from. It is run by the normal ``run`` command with ``--generation``; the
SIMXAI case schema (``DatasetCase``) does not apply to these items.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

DATASET_NAME = "simxai/rag-generation"
DATASET_DESCRIPTION = "Document and model answers, scored deterministically and by RAGAS (#256)."
SUITE = "rag-generation"
ITEM_ID_PREFIX = "rag-generation-"
PACKAGE_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_QUESTIONS = PACKAGE_ROOT / "rag_generation" / "fixture" / "questions.yaml"
FIXTURE_CORPUS = PACKAGE_ROOT / "rag_retrieval" / "fixture" / "corpus"
"""The #254 fixture documents. They are ingested as global documents for the live run."""

QuestionType = Literal[
    "document",
    "unanswerable",
    "prediction",
    "trap_document_question",
    "trap_model_question",
]


class GenerationQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    type: QuestionType
    question: str = Field(min_length=3)
    expected_source: Literal["document", "model"]
    """Where the answer should come from. ``model`` questions must not search the documents."""
    answerable: bool | None = None
    """Document questions only: ``False`` means the documents do not cover it (abstention is
    expected). ``None`` for model questions, where abstention is not scored."""
    model: str | None = None
    """Catalog name of the uploaded model the turn is about (model questions)."""
    gold_documents: list[str] = Field(default_factory=list)
    reference: str | None = None
    """One-sentence reference answer for RAGAS context precision and recall."""

    @model_validator(mode="after")
    def _consistent(self) -> GenerationQuestion:
        if self.expected_source == "model":
            if self.answerable is not None:
                raise ValueError("a model question has no answerable flag")
            if not self.model:
                raise ValueError("a model question needs the catalog model it is about")
            if self.gold_documents or self.reference:
                raise ValueError("a model question has no gold documents or reference")
            return self
        if self.answerable is None:
            raise ValueError("a document question needs answerable true or false")
        if self.answerable and (not self.gold_documents or not self.reference):
            raise ValueError("an answerable question needs gold_documents and a reference")
        if not self.answerable and (self.gold_documents or self.reference):
            raise ValueError("an unanswerable question has no gold documents or reference")
        return self


class GenerationQuestionFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    questions: list[GenerationQuestion] = Field(min_length=1)

    @model_validator(mode="after")
    def _ids_are_unique(self) -> GenerationQuestionFile:
        seen: set[str] = set()
        for question in self.questions:
            if question.id in seen:
                raise ValueError(f"duplicate question id {question.id!r}")
            seen.add(question.id)
        return self


def load_questions(path: Path) -> list[GenerationQuestion]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return GenerationQuestionFile.model_validate(raw).questions


def item_id(question_id: str) -> str:
    """Dataset item ids are unique across the whole Langfuse project, so they carry a prefix."""
    return ITEM_ID_PREFIX + question_id


def dataset_item(question: GenerationQuestion) -> dict[str, Any]:
    """The Langfuse dataset item of one question: the turn to send and the expected source."""
    turn: dict[str, Any] = {"text": question.question, "attachments": []}
    case_input: dict[str, Any] = {"turns": [turn]}
    if question.model:
        case_input["models"] = [{"alias": question.model, "catalog_name": question.model}]
    expected: dict[str, Any] = {
        "expected_source": question.expected_source,
        "answerable": question.answerable,
        "gold_documents": list(question.gold_documents),
        "reference": question.reference,
    }
    return {
        "id": item_id(question.id),
        "input": case_input,
        "expected_output": expected,
        "metadata": {
            "suite": SUITE,
            "question_id": question.id,
            "type": question.type,
            "budgets": {"timeout_seconds": 240.0, "max_tool_calls": 4},
        },
    }


def sync_dataset(client: Any, questions: list[GenerationQuestion]) -> int:
    """Create the dataset if missing and upsert one item per question. Returns the item count."""
    try:
        client.get_dataset(DATASET_NAME)
    except Exception:  # noqa: BLE001 - SDK error types vary; absence means create
        client.create_dataset(name=DATASET_NAME, description=DATASET_DESCRIPTION)
    for question in questions:
        item = dataset_item(question)
        client.create_dataset_item(
            dataset_name=DATASET_NAME,
            id=item["id"],
            input=item["input"],
            expected_output=item["expected_output"],
            metadata=item["metadata"],
        )
    return len(questions)
