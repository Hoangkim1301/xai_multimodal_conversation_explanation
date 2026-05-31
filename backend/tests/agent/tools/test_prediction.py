import pickle

import pytest
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

from src.agent.tools.prediction.tool import get_prediction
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


# ---------------------------------------------------------------------------
# get_prediction
# ---------------------------------------------------------------------------


def test_prediction_returns_label_and_confidence(iris_record):
    result = get_prediction.invoke(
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
    assert isinstance(result["predicted_label"], str)
    assert result["confidence"] is not None
    assert 0.0 <= result["confidence"] <= 1.0
    assert result["model_id"] == iris_record.model_id


def test_prediction_all_probabilities_sum_to_one(iris_record):
    result = get_prediction.invoke(
        {
            "instance": {
                "sepal_length": 6.0,
                "sepal_width": 2.7,
                "petal_length": 5.1,
                "petal_width": 1.6,
            }
        }
    )
    assert result.get("all_probabilities") is not None
    total = sum(result["all_probabilities"].values())
    assert abs(total - 1.0) < 1e-6


def test_prediction_missing_features_returns_error(iris_record, iris_metadata):
    result = get_prediction.invoke(
        {"instance": {"sepal_length": 5.1}}   # missing 3 features
    )
    assert "error" in result
    assert "missing" in result["error"].lower()


def test_prediction_no_model_loaded_returns_error():
    # No model registered — registry is empty after autouse reset
    result = get_prediction.invoke({"instance": {"x": 1}})
    assert "error" in result
    assert "upload" in result["error"].lower()


def test_prediction_returns_correct_type(iris_record):
    result = get_prediction.invoke(
        {
            "instance": {
                "sepal_length": 5.9,
                "sepal_width": 3.0,
                "petal_length": 5.1,
                "petal_width": 1.8,
            }
        }
    )
    assert result["predicted_label"] in (iris_record.classes or [])
