import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

from src.agent.tools.global_expl.tool import get_global_explanation
from src.models import loader, metadata as meta_module
from src.models.metadata import DatasetMetadata, FeatureSpec, ModelMetadata


IMAGE_PREPROCESSING = {
    "size": [28, 28],
    "color_mode": "grayscale",
    "normalize_mean": [0.1307],
    "normalize_std": [0.3081],
}


def write_image_training_csv(path):
    pixels = np.zeros((2, 784), dtype=np.uint8)
    pixels[0, 0] = 255
    frame = pd.DataFrame({f"pixel{i}": pixels[:, i] for i in range(784)})
    frame["label"] = [1, 9]
    frame.to_csv(path, index=False)
    return path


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


def test_global_explanation_image_modality_routes_to_image_explainer(
    iris_with_training_data, tmp_path, monkeypatch
):
    iris_with_training_data.modality = "image"
    iris_with_training_data.preprocessing = IMAGE_PREPROCESSING
    iris_with_training_data.classes = [str(i) for i in range(10)]
    loader.set_training_data(
        iris_with_training_data.model_id,
        write_image_training_csv(tmp_path / "image_training.csv"),
    )

    explain_calls = []

    class MockImageExplainer:
        def global_explain(self, model, data, **kwargs):
            explain_calls.append(("image", data))
            return {
                "method": "gradcam_global",
                "average_heatmap_b64": "fake_b64",
                "sample_count": 5,
            }

    monkeypatch.setattr(
        "src.agent.tools.global_expl.tool.ImageExplainer", MockImageExplainer
    )

    result = get_global_explanation.invoke({})

    assert len(explain_calls) == 1
    assert explain_calls[0][0] == "image"
    assert "error" not in result
    assert result["method"] == "gradcam_global"


def test_global_explanation_image_no_training_data_returns_error(
    iris_record, iris_metadata, monkeypatch
):
    iris_record.modality = "image"
    result = get_global_explanation.invoke({})
    assert "error" in result
    assert "training data" in result["error"].lower()


def test_image_global_explanation_receives_4d_training_tensors(
    iris_record, iris_metadata, tmp_path, monkeypatch
):
    iris_record.modality = "image"
    iris_record.preprocessing = IMAGE_PREPROCESSING
    iris_record.classes = [str(i) for i in range(10)]
    csv_path = write_image_training_csv(tmp_path / "image_training.csv")
    loader.set_training_data(iris_record.model_id, csv_path)
    calls = []

    class RecordingImageExplainer:
        def global_explain(self, model, data, **kwargs):
            batches = list(data)
            calls.append(batches)
            return {"method": "gradcam_global", "sample_count": len(batches)}

    monkeypatch.setattr(
        "src.agent.tools.global_expl.tool.ImageExplainer",
        RecordingImageExplainer,
    )
    result = get_global_explanation.invoke({"model_id": iris_record.model_id})

    assert "error" not in result
    assert calls[0][0].shape == (1, 1, 28, 28)


def test_global_explanation_text_modality_routes_to_text_explainer(
    iris_with_training_data, monkeypatch
):
    iris_with_training_data.modality = "text"

    explain_calls = []

    class MockTextExplainer:
        def global_explain(self, model, data, **kwargs):
            explain_calls.append(("text", data))
            return {
                "method": "lime_global",
                "top_tokens": [{"token": "hello", "mean_abs_weight": 0.8}],
                "sample_count": 10,
            }

    monkeypatch.setattr(
        "src.agent.tools.global_expl.tool.TextExplainer", MockTextExplainer
    )

    result = get_global_explanation.invoke({})

    assert len(explain_calls) == 1
    assert explain_calls[0][0] == "text"
    assert "error" not in result
    assert result["method"] == "lime_global"
    assert "top_tokens" in result
