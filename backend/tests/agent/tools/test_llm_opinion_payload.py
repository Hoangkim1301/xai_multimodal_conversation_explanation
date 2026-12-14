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

IRIS_INSTANCE = {
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2,
}


@pytest.fixture(autouse=True)
def reset_state():
    loader.clear_registry()
    meta_module.clear()
    yield
    loader.clear_registry()
    meta_module.clear()


@pytest.fixture
def iris_record(tmp_path):
    X, y = load_iris(return_X_y=True)
    labels = ["setosa", "versicolor", "virginica"]
    clf = DecisionTreeClassifier(max_depth=2).fit(X, [labels[i] for i in y])
    path = tmp_path / "iris_payload.pkl"
    path.write_bytes(pickle.dumps(clf))
    record = loader.load_model(path)
    loader.register(record)
    meta_module.store(
        record.model_id,
        ModelMetadata(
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
        ),
    )
    return record


@pytest.fixture
def regressor_record(tmp_path):
    df = pd.DataFrame({"size": [1.0, 2.0, 3.0, 4.0], "rooms": [1, 2, 3, 4]})
    model = DecisionTreeRegressor(max_depth=2, random_state=42).fit(
        df, np.array([100.0, 200.0, 300.0, 400.0])
    )
    path = tmp_path / "housing_payload.pkl"
    path.write_bytes(pickle.dumps(model))
    record = loader.load_model(path)
    loader.register(record)
    meta_module.store(
        record.model_id,
        ModelMetadata(
            name="Housing regressor",
            dataset=DatasetMetadata(
                name="Housing",
                feature_specs=[
                    FeatureSpec(name="size", dtype="float"),
                    FeatureSpec(name="rooms", dtype="int"),
                ],
            ),
        ),
    )
    return record


class FakeLLM:
    def __init__(self, content):
        self._content = content

    def with_config(self, config):
        return self

    def invoke(self, messages):
        return type("FakeResponse", (), {"content": self._content})()


def _classifier_payload(**overrides):
    payload = {
        "opinion_label": "setosa",
        "confidence_level": "high",
        "rationale": "The feature pattern resembles setosa.",
        "alternatives": [],
    }
    payload.update(overrides)
    return payload


@pytest.mark.parametrize("reply", ["42", "null", "true", "false", "[1, 2]", '"setosa"'])
def test_non_object_json_reply_returns_error_not_exception(iris_record, monkeypatch, reply):
    monkeypatch.setattr(
        "src.agent.tools.llm_opinion.tool.create_llm",
        lambda: FakeLLM(reply),
    )

    result = get_llm_opinion.invoke({"instance": IRIS_INSTANCE})

    assert "error" in result
    assert "json object" in result["error"].lower()
    assert "opinion_label" not in result


def test_non_object_json_list_of_objects_returns_error(iris_record, monkeypatch):
    monkeypatch.setattr(
        "src.agent.tools.llm_opinion.tool.create_llm",
        lambda: FakeLLM(json.dumps([_classifier_payload()])),
    )

    result = get_llm_opinion.invoke({"instance": IRIS_INSTANCE})

    assert "error" in result
    assert "opinion_label" not in result


@pytest.mark.parametrize("bad_value", ["NaN", "Infinity", "-Infinity"])
def test_regressor_non_finite_opinion_value_is_invalid(regressor_record, monkeypatch, bad_value):
    reply = (
        '{"opinion_label": "x", "opinion_value": BAD, "confidence_level": "medium", '
        '"rationale": "Estimate.", "alternatives": []}'.replace("BAD", bad_value)
    )
    monkeypatch.setattr("src.agent.tools.llm_opinion.tool.create_llm", lambda: FakeLLM(reply))

    result = get_llm_opinion.invoke({"instance": {"size": "3.0", "rooms": "3"}})

    assert "error" in result
    assert "finite" in result["error"].lower()
    assert "opinion_value" not in result


@pytest.mark.parametrize("bad_value", ["NaN", "Infinity", "-Infinity"])
def test_classifier_non_finite_opinion_value_is_invalid(iris_record, monkeypatch, bad_value):
    reply = (
        '{"opinion_label": "setosa", "opinion_value": BAD, "confidence_level": "high", '
        '"rationale": "Looks like setosa.", "alternatives": []}'.replace("BAD", bad_value)
    )
    monkeypatch.setattr("src.agent.tools.llm_opinion.tool.create_llm", lambda: FakeLLM(reply))

    result = get_llm_opinion.invoke({"instance": IRIS_INSTANCE})

    assert "error" in result
    assert "finite" in result["error"].lower()


def test_regressor_huge_integer_opinion_value_is_invalid_not_raised(regressor_record, monkeypatch):
    reply = (
        '{"opinion_label": "x", "opinion_value": %s, "confidence_level": "medium", '
        '"rationale": "Estimate.", "alternatives": []}' % ("1" + "0" * 400)
    )
    monkeypatch.setattr("src.agent.tools.llm_opinion.tool.create_llm", lambda: FakeLLM(reply))

    result = get_llm_opinion.invoke({"instance": {"size": "3.0", "rooms": "3"}})

    assert "error" in result


def test_regressor_finite_opinion_value_still_accepted(regressor_record, monkeypatch):
    monkeypatch.setattr(
        "src.agent.tools.llm_opinion.tool.create_llm",
        lambda: FakeLLM(
            json.dumps(
                {
                    "opinion_label": "ignored",
                    "opinion_value": 250,
                    "confidence_level": "low",
                    "rationale": "Estimate.",
                    "alternatives": [],
                }
            )
        ),
    )

    result = get_llm_opinion.invoke({"instance": {"size": "3.0", "rooms": "3"}})

    assert "error" not in result
    assert result["opinion_value"] == 250.0
    assert result["opinion_label"] == "250.0"
    json.dumps(result, allow_nan=False)
