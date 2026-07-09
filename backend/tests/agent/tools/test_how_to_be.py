import pickle

import pytest
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

from src.agent.tools.how_to_be.tool import explain_how_to_be_that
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


def test_how_to_be_returns_counterfactuals(iris_record, iris_metadata):
    result = explain_how_to_be_that.invoke(
        {
            "instance": {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
            },
            "target_label": "virginica",
        }
    )
    assert "error" not in result
    assert "original_prediction" in result
    assert "target_label" in result
    assert "counterfactuals" in result
    assert "method" in result


def test_how_to_be_includes_original_and_target(iris_record, iris_metadata):
    result = explain_how_to_be_that.invoke(
        {
            "instance": {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
            },
            "target_label": "virginica",
        }
    )
    assert result["target_label"] == "virginica"
    assert result["original_prediction"] != result["target_label"]


def test_how_to_be_no_model_loaded_returns_error():
    result = explain_how_to_be_that.invoke(
        {"instance": {"x": 1}, "target_label": "positive"}
    )
    assert "error" in result
    assert "upload" in result["error"].lower()


def test_how_to_be_rejects_non_tabular_modalities(iris_record, iris_metadata):
    iris_record.modality = "text"
    result = explain_how_to_be_that.invoke(
        {"instance": {"text": "hello world"}, "target_label": "positive"}
    )
    assert "error" in result
    assert "tabular" in result["error"].lower()
