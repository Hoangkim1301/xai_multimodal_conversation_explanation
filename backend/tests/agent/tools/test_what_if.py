import pickle

import pytest
import numpy as np
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

from src.agent.tools.what_if.tool import explain_what_if
from src.models import loader, metadata as meta_module
from src.models.metadata import DatasetMetadata, FeatureSpec, ModelMetadata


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
    clf = DecisionTreeClassifier(max_depth=2).fit(X, y)
    path = tmp_path / "iris.pkl"
    path.write_bytes(pickle.dumps(clf))
    record = loader.load_model(path)
    loader.register(record)
    return record


@pytest.fixture
def iris_metadata(iris_record):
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
            target_classes=["setosa", "versicolor", "virginica"],
        ),
    )
    meta_module.store(iris_record.model_id, meta)
    return meta


@pytest.fixture
def string_label_record(tmp_path):
    X, y = load_iris(return_X_y=True)
    label_names = np.array(["setosa", "versicolor", "virginica"])
    y_labels = label_names[y]
    clf = DecisionTreeClassifier(max_depth=2).fit(X, y_labels)
    path = tmp_path / "iris_string_labels.pkl"
    path.write_bytes(pickle.dumps(clf))
    record = loader.load_model(path)
    loader.register(record)

    meta = ModelMetadata(
        name="Iris string labels",
        dataset=DatasetMetadata(
            name="Iris",
            feature_specs=[
                FeatureSpec(name="sepal_length", dtype="float"),
                FeatureSpec(name="sepal_width", dtype="float"),
                FeatureSpec(name="petal_length", dtype="float"),
                FeatureSpec(name="petal_width", dtype="float"),
            ],
            target_classes=["setosa", "versicolor", "virginica"],
        ),
    )
    meta_module.store(record.model_id, meta)
    return record


def test_what_if_returns_prediction_and_probabilities(iris_record, iris_metadata):
    result = explain_what_if.invoke(
        {
            "instance": {
                "sepal_length": 6.5,
                "sepal_width": 3.0,
                "petal_length": 5.2,
                "petal_width": 2.0,
            }
        }
    )
    assert "error" not in result
    assert "prediction" in result
    assert isinstance(result["prediction"], str)
    assert result["model_id"] == iris_record.model_id


def test_what_if_returns_input_features(iris_record, iris_metadata):
    result = explain_what_if.invoke(
        {
            "instance": {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
            }
        }
    )
    assert "input_features" in result
    assert result["input_features"]["sepal_length"] == 5.1


def test_what_if_no_model_loaded_returns_error():
    result = explain_what_if.invoke({"instance": {"x": 1}})
    assert "error" in result
    assert "upload" in result["error"].lower()


def test_what_if_prediction_in_classes(iris_record, iris_metadata):
    result = explain_what_if.invoke(
        {
            "instance": {
                "sepal_length": 5.9,
                "sepal_width": 3.0,
                "petal_length": 5.1,
                "petal_width": 1.8,
            }
        }
    )
    assert result["prediction"] in (iris_record.classes or [])


def test_what_if_handles_string_class_labels(string_label_record):
    result = explain_what_if.invoke(
        {
            "instance": {
                "sepal_length": 5.9,
                "sepal_width": 3.0,
                "petal_length": 5.1,
                "petal_width": 1.8,
            }
        }
    )
    assert "error" not in result, f"Error: {result.get('error')}"
    assert result["prediction"] in {"setosa", "versicolor", "virginica"}
