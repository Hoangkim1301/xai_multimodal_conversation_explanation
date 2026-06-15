import pickle

import pandas as pd
import pytest
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

from src.agent.tools.global_expl.tool import get_global_explanation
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
def iris_with_training_data(iris_record, iris_metadata, tmp_path):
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


def test_global_explanation_returns_feature_importances(iris_with_training_data):
    result = get_global_explanation.invoke({})
    assert "error" not in result, f"Unexpected error: {result.get('error')}"
    assert "feature_importances" in result
    assert isinstance(result["feature_importances"], dict)
    assert len(result["feature_importances"]) == 4
    assert result["method"] in ("shap_global", "feature_importances_")


def test_global_explanation_no_model_returns_error():
    result = get_global_explanation.invoke({})
    assert "error" in result
    assert "upload" in result["error"].lower()
