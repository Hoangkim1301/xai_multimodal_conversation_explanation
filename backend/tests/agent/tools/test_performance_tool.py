import pickle

import pandas as pd
import pytest
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

from src.agent.tools.performance.tool import get_model_performance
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
def iris_with_training_data(iris_record, tmp_path):
    X, y = load_iris(return_X_y=True)
    df = pd.DataFrame(
        X,
        columns=["sepal_length", "sepal_width", "petal_length", "petal_width"],
    )
    df["target"] = y
    csv_path = tmp_path / "iris_training.csv"
    df.to_csv(csv_path, index=False)
    loader.set_training_data(iris_record.model_id, csv_path)
    return iris_record


def test_performance_returns_all_metrics(iris_with_training_data, iris_metadata):
    result = get_model_performance.invoke({"metric": "all"})
    assert "error" not in result, f"Unexpected error: {result.get('error')}"
    assert "accuracy" in result
    assert "f1_macro" in result
    assert "precision_macro" in result
    assert "recall_macro" in result
    assert "n_samples" in result


def test_performance_single_metric(iris_with_training_data, iris_metadata):
    result = get_model_performance.invoke({"metric": "accuracy"})
    assert "error" not in result
    assert "accuracy" in result
    assert "f1_macro" not in result


def test_performance_no_training_data_returns_error(iris_record, iris_metadata):
    result = get_model_performance.invoke({"metric": "all"})
    assert "error" in result
    assert "training data" in result["error"].lower()


def test_performance_no_model_returns_error():
    result = get_model_performance.invoke({"metric": "all"})
    assert "error" in result
    assert "upload" in result["error"].lower()
