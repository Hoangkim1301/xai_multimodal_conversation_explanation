"""Tests for model-scoped documentation search tools."""

import json

import pytest
from langchain_core.messages import ToolMessage

from src.agent.tools.model_knowledge_glob.tool import glob_model_knowledge
from src.agent.tools.model_knowledge_grep.tool import grep_model_knowledge
from src.agent.tools.runner import _attach_model_used
from src.models import knowledge_store, loader
from src.models.loader import ModelRecord


@pytest.fixture(autouse=True)
def reset_models():
    loader.clear_registry()
    yield
    loader.clear_registry()


@pytest.fixture
def two_models(tmp_path, monkeypatch):
    monkeypatch.setattr("src.config.settings.settings.upload_dir", str(tmp_path))
    records = []
    for model_id in ("model-a", "model-b"):
        record = ModelRecord(
            model_id=model_id,
            path=tmp_path / f"{model_id}.pkl",
            model=None,
            model_type="classifier",
            framework="test",
            modality="tabular",
            n_classes=2,
            classes=["no", "yes"],
        )
        loader.register(record)
        records.append(record)
    return records


def test_glob_and_grep_are_scoped_to_the_selected_model(two_models):
    first, second = two_models
    knowledge_store.save_document(first.model_id, "guide.md", "The A model detects fraud.")
    knowledge_store.save_document(second.model_id, "other.txt", "B model documentation.")

    files = glob_model_knowledge.invoke({"model_id": first.model_id, "pattern": "*.md"})
    matches = grep_model_knowledge.invoke({"model_id": first.model_id, "query": "FRAUD"})

    assert files["documents"] == ["guide.md"]
    assert matches["matches"] == [
        {"filename": "guide.md", "line_number": 1, "snippet": "The A model detects fraud."}
    ]


@pytest.mark.parametrize("pattern", ["../*", "folder/*.md", r"folder\\*.md"])
def test_glob_rejects_paths(pattern, two_models):
    result = glob_model_knowledge.invoke({"model_id": two_models[0].model_id, "pattern": pattern})
    assert "error" in result


def test_grep_uses_literal_queries_and_caps_serialized_results(two_models):
    model = two_models[0]
    lines = [
        "Cat.* is a literal match",
        "cat123 is not a literal match",
        " " * 200 + "Cat.* " + "x" * 320,
    ]
    lines.extend(f"Cat.* {index} " + "x" * 400 for index in range(20))
    knowledge_store.save_document(model.model_id, "long-guide.txt", "\n".join(lines))

    result = grep_model_knowledge.invoke({"model_id": model.model_id, "query": "cat.*"})

    assert result["matches"][0]["line_number"] == 1
    assert all("Cat.*" in match["snippet"] for match in result["matches"])
    assert all(len(match["snippet"]) <= 300 for match in result["matches"])
    assert len(result["matches"]) <= 15
    assert result["truncated"] is True
    assert len(json.dumps(result)) <= 5000


def test_grep_marks_truncated_only_when_matches_are_omitted(two_models):
    model = two_models[0]
    knowledge_store.save_document(
        model.model_id,
        "exact-limit.txt",
        "\n".join(f"target {index}" for index in range(15)),
    )

    result = grep_model_knowledge.invoke({"model_id": model.model_id, "query": "target"})

    assert len(result["matches"]) == 15
    assert result["truncated"] is False


def test_unknown_explicit_model_does_not_fall_back_to_active(two_models):
    result = grep_model_knowledge.invoke({"model_id": "missing", "query": "anything"})
    assert "error" in result
    assert "missing" in result["error"]


def test_runner_keeps_bounded_search_results_unmodified(two_models):
    message = ToolMessage(
        content=json.dumps({"model_id": two_models[0].model_id, "matches": [], "truncated": False}),
        tool_call_id="call-1",
        name="grep_model_knowledge",
    )
    result = _attach_model_used(
        {"messages": [message]},
        {
            "selected_model_id": two_models[0].model_id,
            "model_catalog": [
                {"model_id": two_models[0].model_id, "name": "x" * 6000}
            ],
        },
    )

    content = json.loads(result["messages"][0].content)
    assert "model_used" not in content
    assert len(result["messages"][0].content) <= 5000
