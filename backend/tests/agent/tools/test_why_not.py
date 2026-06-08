import pickle

import pytest
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

from src.agent.tools.why_not.tool import explain_why_not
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


def test_why_not_returns_expected_label_in_result(iris_record, iris_metadata):
    # Use record.classes (e.g. "0", "1", "2") since the model was fitted on
    # numpy arrays without named class labels
    target_label = [c for c in iris_record.classes if c != iris_record.classes[0]][0]
    result = explain_why_not.invoke(
        {
            "instance": {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
            },
            "expected_label": target_label,
        }
    )
    assert "error" not in result, f"Error: {result.get('error')}"
    assert result["expected_label"] == target_label
    assert "actual_prediction" in result
    assert isinstance(result["opposing_features"], list)
    assert isinstance(result["supporting_features"], list)


def test_why_not_expected_matches_actual_returns_note(iris_record, iris_metadata):
    result = explain_why_not.invoke(
        {
            "instance": {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
            },
            "expected_label": iris_record.classes[0],
        }
    )
    assert "error" not in result
    assert result["actual_prediction"] == result["expected_label"]
    assert "note" in result


def test_why_not_unknown_label_returns_error(iris_record, iris_metadata):
    result = explain_why_not.invoke(
        {
            "instance": {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
            },
            "expected_label": "nonexistent",
        }
    )
    assert "error" in result


def test_why_not_no_model_loaded_returns_error():
    result = explain_why_not.invoke(
        {"instance": {"x": 1}, "expected_label": "positive"}
    )
    assert "error" in result
    assert "upload" in result["error"].lower()
