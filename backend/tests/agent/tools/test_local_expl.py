import json
import pickle

import pytest
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

from src.agent.tools.local_expl.tool import get_local_explanation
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


def test_local_explanation_returns_shap_values(iris_record, iris_metadata):
    result = get_local_explanation.invoke(
        {
            "instance": {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
            }
        }
    )
    assert "error" not in result, f"Unexpected error: {result.get('error')}"
    assert result["method"] in ("shap", "lime")
    assert isinstance(result["feature_importances"], dict)
    assert len(result["feature_importances"]) == 4
    if "plot_json" in result and result["plot_json"]:
        json.dumps(result["plot_json"])


def test_local_explanation_no_model_returns_error():
    result = get_local_explanation.invoke(
        {"instance": {"sepal_length": 5.1, "sepal_width": 3.5}}
    )
    assert "error" in result
    assert "upload" in result["error"].lower()


def test_local_explanation_missing_features_returns_result(iris_record, iris_metadata):
    result = get_local_explanation.invoke(
        {"instance": {"wrong_feature": 1.0, "another_wrong": 2.0}}
    )
    assert isinstance(result, dict)
