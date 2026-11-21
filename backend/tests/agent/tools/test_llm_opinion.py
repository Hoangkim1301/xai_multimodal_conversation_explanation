import json
import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from src.agent.tools.llm_opinion.tool import get_llm_opinion
from src.models import loader
from src.models import metadata as meta_module
from src.models.metadata import DatasetMetadata, FeatureSpec, ModelMetadata


@pytest.fixture(autouse=True)
def reset_state():
    loader.clear_registry()
    meta_module.clear()
    yield
    loader.clear_registry()
    meta_module.clear()


@pytest.fixture
def string_label_record(tmp_path):
    X, y = load_iris(return_X_y=True)
    labels = ["setosa", "versicolor", "virginica"]
    y_labels = [labels[i] for i in y]
    clf = DecisionTreeClassifier(max_depth=2).fit(X, y_labels)
    path = tmp_path / "iris_string.pkl"
    path.write_bytes(pickle.dumps(clf))
    record = loader.load_model(path)
    loader.register(record)

    meta = ModelMetadata(
        name="Iris classifier",
        dataset=DatasetMetadata(
            name="Iris",
            feature_specs=[
                FeatureSpec(name="sepal_length", dtype="float"),
                FeatureSpec(name="sepal_width", dtype="float"),
                FeatureSpec(name="petal_length", dtype="float"),
                FeatureSpec(name="petal_width", dtype="float"),
            ],
            target_classes=labels,
        ),
    )
    meta_module.store(record.model_id, meta)
    return record


@pytest.fixture
def tabular_regressor_record(tmp_path):
    df = pd.DataFrame(
        {
            "size": [1.0, 2.0, 3.0, 4.0],
            "rooms": [1, 2, 3, 4],
        }
    )
    y = np.array([100.0, 200.0, 300.0, 400.0])

    model = DecisionTreeRegressor(max_depth=2, random_state=42).fit(df, y)
    path = tmp_path / "housing_regressor.pkl"
    path.write_bytes(pickle.dumps(model))
    record = loader.load_model(path)
    loader.register(record)

    meta = ModelMetadata(
        name="Housing regressor",
        dataset=DatasetMetadata(
            name="Housing",
            feature_specs=[
                FeatureSpec(name="size", dtype="float"),
                FeatureSpec(name="rooms", dtype="int"),
            ],
        ),
    )
    meta_module.store(record.model_id, meta)
    return record


class FakeLLM:
    def __init__(self, content):
        self._content = content

    def with_config(self, config):
        return self

    def invoke(self, messages):
        return type("FakeResponse", (), {"content": self._content})()


def test_llm_opinion_marks_inner_llm_call_nostream(string_label_record, monkeypatch):
    class TaggedFakeLLM(FakeLLM):
        def __init__(self, content):
            super().__init__(content)
            self.configs = []

        def with_config(self, config):
            self.configs.append(config)
            return self

    llm = TaggedFakeLLM(
        json.dumps(
            {
                "opinion_label": "setosa",
                "confidence_level": "high",
                "rationale": "The feature pattern resembles setosa.",
                "alternatives": [],
            }
        )
    )
    monkeypatch.setattr("src.agent.tools.llm_opinion.tool.create_llm", lambda: llm)

    result = get_llm_opinion.invoke(
        {
            "instance": {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
            }
        }
    )

    assert "error" not in result
    assert llm.configs == [{"tags": ["nostream"]}]


def test_llm_opinion_missing_model_returns_error():
    result = get_llm_opinion.invoke({"instance": {"x": 1}})
    assert "error" in result
    assert "upload" in result["error"].lower()


def test_llm_opinion_rejects_image_models(string_label_record):
    string_label_record.modality = "image"
    result = get_llm_opinion.invoke({"instance": {"instance_id": "abc"}})
    assert "error" in result
    assert "tabular and text" in result["error"].lower()


def test_llm_opinion_allows_tabular_regressor(tabular_regressor_record, monkeypatch):
    monkeypatch.setattr(
        "src.agent.tools.llm_opinion.tool.create_llm",
        lambda: FakeLLM(
            json.dumps(
                {
                    "opinion_label": "305.5",
                    "opinion_value": 305.5,
                    "confidence_level": "medium",
                    "rationale": "The size and room count suggest a mid-range price.",
                    "alternatives": [],
                }
            )
        ),
    )

    result = get_llm_opinion.invoke(
        {
            "instance": {
                "size": "3.0",
                "rooms": "3",
            }
        }
    )
    assert "error" not in result, f"Error: {result.get('error')}"
    assert result["modality"] == "tabular"
    assert result["model_type"] == "regressor"
    assert result["opinion_value"] == 305.5
    assert result["opinion_label"] == "305.5"
    assert result["confidence_level"] == "medium"


def test_llm_opinion_returns_tabular_opinion(string_label_record, monkeypatch):
    monkeypatch.setattr(
        "src.agent.tools.llm_opinion.tool.create_llm",
        lambda: FakeLLM(
            json.dumps(
                {
                    "opinion_label": "setosa",
                    "confidence_level": "high",
                    "rationale": "The feature pattern looks like class 0.",
                    "alternatives": ["versicolor"],
                }
            )
        ),
    )

    result = get_llm_opinion.invoke(
        {
            "instance": {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
            }
        }
    )

    assert "error" not in result
    assert result["opinion_label"] == "setosa"
    assert result["confidence_level"] == "high"
    assert result["basis"] == "llm_only"


def test_llm_opinion_returns_text_opinion(string_label_record, monkeypatch):
    string_label_record.modality = "text"
    monkeypatch.setattr(
        "src.agent.tools.llm_opinion.tool.create_llm",
        lambda: FakeLLM(
            json.dumps(
                {
                    "opinion_label": "setosa",
                    "confidence_level": "medium",
                    "rationale": "The text sounds simple and direct.",
                    "alternatives": [],
                }
            )
        ),
    )

    result = get_llm_opinion.invoke({"instance": {"text": "hello world"}})
    assert "error" not in result
    assert result["modality"] == "text"
    assert result["confidence_level"] == "medium"


def test_llm_opinion_rejects_invalid_json(string_label_record, monkeypatch):
    monkeypatch.setattr(
        "src.agent.tools.llm_opinion.tool.create_llm",
        lambda: FakeLLM("not valid json"),
    )

    result = get_llm_opinion.invoke(
        {
            "instance": {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
            }
        }
    )
    assert "error" in result
    assert "opinion" in result["error"].lower()


def test_llm_opinion_parses_text_when_reasoning_blocks_present(
    string_label_record, monkeypatch
):  # Review focus 5
    payload = json.dumps(
        {
            "opinion_label": "setosa",
            "confidence_level": "high",
            "rationale": "The feature pattern resembles setosa.",
            "alternatives": [],
        }
    )
    llm = FakeLLM(
        [
            {"type": "thinking", "thinking": "Weighing the features.", "index": 0},
            {"type": "text", "text": payload, "index": 1},
        ]
    )
    monkeypatch.setattr("src.agent.tools.llm_opinion.tool.create_llm", lambda: llm)

    result = get_llm_opinion.invoke(
        {
            "instance": {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
            }
        }
    )

    assert "error" not in result
    assert result["opinion_label"] == "setosa"
