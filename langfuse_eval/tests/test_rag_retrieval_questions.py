"""The retrieval question file: schema rules, the fixture file and the dataset item shape."""

import pytest
import yaml
from pydantic import ValidationError

from langfuse_eval.rag_retrieval.questions import (
    FIXTURE_QUESTIONS,
    QuestionFile,
    dataset_item,
    item_id,
    load_questions,
)


def _question(**overrides):
    base = {
        "id": "q-1",
        "question": "How long should the sensor warm up?",
        "type": "factual",
        "gold": [{"document": "a.md", "page_start": 2, "page_end": 2}],
    }
    base.update(overrides)
    return base


def _file(*questions):
    return QuestionFile.model_validate({"questions": list(questions)})


def test_the_fixture_question_file_loads_with_every_question_type():
    questions = load_questions(FIXTURE_QUESTIONS)

    assert len(questions) == 6
    assert {q.type for q in questions} == {
        "factual",
        "table",
        "multi_section",
        "cross_document",
        "unanswerable",
    }
    assert [q for q in questions if not q.answerable] == [
        q for q in questions if q.type == "unanswerable"
    ]


def test_an_unanswerable_question_must_have_no_gold():
    with pytest.raises(ValidationError, match="no gold"):
        _file(_question(type="unanswerable"))


def test_an_answerable_question_needs_a_gold_span():
    with pytest.raises(ValidationError, match="at least one gold span"):
        _file(_question(gold=[]))


def test_a_gold_span_needs_pages_or_a_section_and_ordered_pages():
    with pytest.raises(ValidationError, match="pages, a section_prefix"):
        _file(_question(gold=[{"document": "a.md"}]))
    with pytest.raises(ValidationError, match="before page_start"):
        _file(_question(gold=[{"document": "a.md", "page_start": 4, "page_end": 2}]))
    _file(_question(gold=[{"document": "a.md", "section_prefix": "2 Calibration"}]))


def test_unknown_keys_and_chunk_ids_are_refused():
    with pytest.raises(ValidationError):
        _file(_question(chunk_ids=["c1"]))
    with pytest.raises(ValidationError):
        _file(_question(gold=[{"document": "a.md", "page_start": 1, "chunk_id": "x"}]))


def test_question_ids_are_unique_and_slug_shaped():
    with pytest.raises(ValidationError, match="duplicate"):
        _file(_question(), _question())
    with pytest.raises(ValidationError):
        _file(_question(id="Not A Slug"))


def test_a_dataset_item_carries_the_question_type_and_gold_in_expected_output():
    question = _file(_question()).questions[0]

    item = dataset_item(question)

    assert item["id"] == item_id("q-1") == "rag-retrieval-q-1"
    assert item["input"] == {"question": "How long should the sensor warm up?", "type": "factual"}
    assert item["expected_output"]["answerable"] is True
    assert item["expected_output"]["gold"] == [
        {"document": "a.md", "page_start": 2, "page_end": 2, "section_prefix": None}
    ]
    assert item["metadata"] == {"question_id": "q-1", "type": "factual", "verified": False}


def test_a_yaml_file_may_be_a_bare_list(tmp_path):
    path = tmp_path / "q.yaml"
    path.write_text(yaml.safe_dump([_question()]), encoding="utf-8")

    assert [q.id for q in load_questions(path)] == ["q-1"]
