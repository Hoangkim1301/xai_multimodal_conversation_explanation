"""The generation question file: schema rules, the committed fixture and the dataset items."""

from pathlib import Path

import pydantic
import pytest

from langfuse_eval.rag_generation.questions import (
    FIXTURE_CORPUS,
    FIXTURE_QUESTIONS,
    GenerationQuestion,
    dataset_item,
    item_id,
    load_questions,
    sync_dataset,
)


def question(**overrides) -> dict:
    base = {
        "id": "q-1",
        "type": "document",
        "question": "How long is the warm-up?",
        "expected_source": "document",
        "answerable": True,
        "gold_documents": ["zephyr_handbook.md"],
        "reference": "30 minutes.",
    }
    base.update(overrides)
    return base


def test_the_committed_fixture_has_between_eight_and_twelve_valid_items() -> None:
    questions = load_questions(FIXTURE_QUESTIONS)
    assert 8 <= len(questions) <= 12
    assert len({q.id for q in questions}) == len(questions)


def test_the_fixture_covers_every_kind_of_case_the_ticket_asks_for() -> None:
    questions = load_questions(FIXTURE_QUESTIONS)
    types = {q.type for q in questions}
    assert {
        "document",
        "unanswerable",
        "prediction",
        "trap_document_question",
        "trap_model_question",
    } <= types
    assert any(q.answerable is True for q in questions)
    assert any(q.answerable is False for q in questions)


def test_the_fixture_documents_exist_in_the_shared_corpus() -> None:
    names = {path.name for path in Path(FIXTURE_CORPUS).glob("*.md")}
    for q in load_questions(FIXTURE_QUESTIONS):
        assert set(q.gold_documents) <= names


def test_a_document_question_needs_answerable_true_or_false() -> None:
    with pytest.raises(pydantic.ValidationError, match="answerable"):
        GenerationQuestion.model_validate(question(answerable=None))


def test_an_answerable_question_needs_gold_documents_and_a_reference() -> None:
    with pytest.raises(pydantic.ValidationError, match="gold_documents"):
        GenerationQuestion.model_validate(question(gold_documents=[]))
    with pytest.raises(pydantic.ValidationError, match="gold_documents"):
        GenerationQuestion.model_validate(question(reference=None))


def test_an_unanswerable_question_has_no_gold() -> None:
    with pytest.raises(pydantic.ValidationError, match="unanswerable"):
        GenerationQuestion.model_validate(question(answerable=False))


MODEL_QUESTION = {
    "type": "prediction",
    "expected_source": "model",
    "answerable": None,
    "gold_documents": [],
    "reference": None,
}


def test_a_model_question_names_its_model_and_no_answerable_flag() -> None:
    GenerationQuestion.model_validate(question(**MODEL_QUESTION, model="heart-risk"))
    with pytest.raises(pydantic.ValidationError, match="catalog model"):
        GenerationQuestion.model_validate(question(**MODEL_QUESTION))
    with pytest.raises(pydantic.ValidationError, match="answerable"):
        GenerationQuestion.model_validate(
            question(**{**MODEL_QUESTION, "answerable": True}, model="heart-risk")
        )


def test_unknown_keys_are_refused() -> None:
    with pytest.raises(pydantic.ValidationError):
        GenerationQuestion.model_validate(question(expected_tools=["x"]))


def test_dataset_item_sends_one_turn_and_keeps_the_expected_source() -> None:
    item = dataset_item(GenerationQuestion.model_validate(question()))
    assert item["id"] == item_id("q-1") == "rag-generation-q-1"
    assert item["input"] == {"turns": [{"text": "How long is the warm-up?", "attachments": []}]}
    assert item["expected_output"] == {
        "expected_source": "document",
        "answerable": True,
        "gold_documents": ["zephyr_handbook.md"],
        "reference": "30 minutes.",
    }
    assert item["metadata"]["suite"] == "rag-generation"


def test_a_model_item_references_the_model_in_the_case_input() -> None:
    item = dataset_item(
        GenerationQuestion.model_validate(question(**MODEL_QUESTION, model="heart-risk"))
    )
    assert item["input"]["models"] == [{"alias": "heart-risk", "catalog_name": "heart-risk"}]


class FakeClient:
    def __init__(self, exists: bool) -> None:
        self.exists = exists
        self.created: list[str] = []
        self.items: list[str] = []

    def get_dataset(self, name):
        if not self.exists:
            raise LookupError(name)
        return None

    def create_dataset(self, *, name, description):
        self.created.append(name)

    def create_dataset_item(self, *, dataset_name, id, input, expected_output, metadata):
        self.items.append(id)


def test_sync_creates_the_dataset_when_missing_and_upserts_every_item() -> None:
    client = FakeClient(exists=False)
    count = sync_dataset(client, load_questions(FIXTURE_QUESTIONS))
    assert client.created == ["simxai/rag-generation"]
    assert len(client.items) == count


def test_sync_does_not_recreate_an_existing_dataset() -> None:
    client = FakeClient(exists=True)
    sync_dataset(client, load_questions(FIXTURE_QUESTIONS))
    assert client.created == []
