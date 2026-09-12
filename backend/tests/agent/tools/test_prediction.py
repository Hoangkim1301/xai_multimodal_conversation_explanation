import pickle

import pytest
import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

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


@pytest.fixture
def categorical_pipeline_record(tmp_path):
    df = pd.DataFrame(
        {
            "color": ["red", "red", "blue", "blue"],
            "weight": [1.0, 1.1, 3.5, 3.7],
        }
    )
    y = ["light", "light", "heavy", "heavy"]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ["color"],
            ),
            ("numeric", "passthrough", ["weight"]),
        ]
    )
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(n_estimators=20, random_state=42),
            ),
        ]
    ).fit(df, y)

    path = tmp_path / "categorical_pipeline.pkl"
    path.write_bytes(pickle.dumps(model))
    record = loader.load_model(path)
    loader.register(record)

    meta = ModelMetadata(
        name="Categorical pipeline",
        dataset=DatasetMetadata(
            name="Toy categories",
            feature_specs=[
                FeatureSpec(name="color", dtype="category"),
                FeatureSpec(name="weight", dtype="float"),
            ],
            target_classes=["light", "heavy"],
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

    path = tmp_path / "tabular_regressor.pkl"
    path.write_bytes(pickle.dumps(model))
    record = loader.load_model(path)
    loader.register(record)

    meta = ModelMetadata(
        name="Toy regressor",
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


def test_prediction_handles_string_class_labels(string_label_record):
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
    assert "error" not in result, f"Error: {result.get('error')}"
    assert result["predicted_label"] in {"setosa", "versicolor", "virginica"}


# ---------------------------------------------------------------------------
# Modality-aware dispatch
# ---------------------------------------------------------------------------


def test_predict_image_no_instance_id(iris_record, monkeypatch):
    iris_record.modality = "image"
    result = get_prediction.invoke({"instance": {}})
    assert "error" in result
    assert "instance_id" in result["error"]


def test_predict_image_includes_preprocessing_details(iris_record, monkeypatch):
    import torch

    iris_record.modality = "image"
    iris_record.classes = ["cat", "dog"]
    iris_record.model = lambda tensor: torch.tensor([[2.0, 0.5]])

    from src.models.instance_store import ImageTransformInfo

    info = ImageTransformInfo(
        original_size={"width": 80, "height": 40},
        resized_content_size={"width": 32, "height": 16},
        model_input_size={"width": 32, "height": 32},
        scale=0.4,
        padding={"left": 0, "top": 8, "right": 0, "bottom": 8},
        color_mode="rgb",
        resize_mode="letterbox",
        resize_applied=True,
        normalization_applied=False,
    )
    monkeypatch.setattr(
        "src.models.instance_store.load_tensor_with_info",
        lambda instance_id, **kwargs: (torch.zeros((1, 3, 32, 32)), info),
    )

    result = get_prediction.invoke({"instance": {"instance_id": "image-1"}})

    assert "error" not in result
    assert result["predicted_label"] == "cat"
    assert result["preprocessing_applied"]["model_input_size"] == {
        "width": 32,
        "height": 32,
    }


def test_predict_text_empty_string(iris_record, monkeypatch):
    iris_record.modality = "text"
    result = get_prediction.invoke({"instance": {"text": ""}})
    assert "error" in result


def test_predict_text_returns_label(iris_record, monkeypatch):
    iris_record.modality = "text"
    import numpy as np
    def mock_predict_fn(self, m):
        def fn(texts):
            return np.array([[0.8, 0.1, 0.1]])
        return fn
    monkeypatch.setattr(
        "src.xai.text.TextExplainer._build_predict_fn",
        mock_predict_fn
    )
    result = get_prediction.invoke({"instance": {"text": "good movie"}})
    assert "error" not in result, f"Error: {result.get('error')}"
    assert result["modality"] == "text"


def test_predict_tabular_unchanged(iris_record):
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
    assert result["modality"] == "tabular"
    assert isinstance(result["predicted_label"], str)


def test_predict_tabular_accepts_text_categories_with_pipeline(
    categorical_pipeline_record,
):
    result = get_prediction.invoke(
        {
            "instance": {
                "color": "red",
                "weight": "1.05",
            }
        }
    )
    assert "error" not in result, f"Error: {result.get('error')}"
    assert result["modality"] == "tabular"
    assert result["predicted_label"] in {"light", "heavy"}


def test_predict_tabular_regressor_returns_predicted_value(
    tabular_regressor_record,
):
    result = get_prediction.invoke(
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
    assert isinstance(result["predicted_value"], float)
    assert result["predicted_label"] == str(result["predicted_value"])
    assert result["confidence"] is None
    assert result["all_probabilities"] is None


def test_predict_tabular_rejects_raw_text_without_pipeline(iris_record, iris_metadata):
    iris_record.model = DecisionTreeClassifier(max_depth=2).fit(
        [[0.0, 0.0, 0.0, 0.0]],
        [0],
    )
    meta = ModelMetadata(
        name="String feature model",
        dataset=DatasetMetadata(
            name="Toy strings",
            feature_specs=[
                FeatureSpec(name="feature_a", dtype="category"),
                FeatureSpec(name="feature_b", dtype="float"),
            ],
            target_classes=["0"],
        ),
    )
    meta_module.store(iris_record.model_id, meta)

    result = get_prediction.invoke(
        {"instance": {"feature_a": "red", "feature_b": "1.2"}}
    )
    assert "error" in result
    assert "pipeline" in result["error"].lower()
