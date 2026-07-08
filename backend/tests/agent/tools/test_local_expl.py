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


def test_local_explanation_accepts_null_prediction_label(
    iris_record, iris_metadata
):
    result = get_local_explanation.invoke(
        {
            "instance": {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
            },
            "prediction_label": None,
        }
    )

    assert "error" not in result, f"Unexpected error: {result.get('error')}"
    assert result["method"] in ("shap", "lime")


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


def test_local_explanation_image_modality_routes_to_image_explainer(
    iris_record, iris_metadata, monkeypatch
):
    iris_record.modality = "image"

    explain_calls = []

    class MockImageExplainer:
        def explain(self, model, instance, **kwargs):
            explain_calls.append(("image", instance))
            return {
                "method": "gradcam",
                "heatmap_b64": "fake_b64",
                "overlay_b64": "fake_b64",
                "top_regions": [],
            }

    monkeypatch.setattr(
        "src.agent.tools.local_expl.tool.ImageExplainer", MockImageExplainer
    )

    import torch
    monkeypatch.setattr(
        "src.models.instance_store.load_tensor",
        lambda instance_id, **kwargs: torch.zeros((1, 3, 224, 224))
    )

    result = get_local_explanation.invoke({"instance": {"instance_id": "test-123"}})

    assert len(explain_calls) == 1
    assert explain_calls[0][0] == "image"
    assert isinstance(result, dict)
    assert "method" in result


def test_local_explanation_text_modality_routes_to_text_explainer(
    iris_record, iris_metadata, monkeypatch
):
    iris_record.modality = "text"

    explain_calls = []

    class MockTextExplainer:
        def explain(self, model, instance, **kwargs):
            explain_calls.append(("text", instance))
            return {
                "method": "lime",
                "predicted_label": "class_0",
                "tokens": ["hello", "world"],
                "weights": [0.5, 0.3],
                "highlighted_text": "hello[0.500] world[0.300]",
            }

    monkeypatch.setattr(
        "src.agent.tools.local_expl.tool.TextExplainer", MockTextExplainer
    )

    result = get_local_explanation.invoke({"instance": {"text": "hello world"}})

    assert len(explain_calls) == 1
    assert explain_calls[0][0] == "text"
    assert "error" not in result
    assert result["tokens"] == ["hello", "world"]
    assert result["weights"] == [0.5, 0.3]


def test_local_expl_image_missing_id(iris_record, monkeypatch):
    """Image modality without instance_id returns error."""
    iris_record.modality = "image"
    monkeypatch.setattr(
        "src.models.instance_store.get_latest_instance_id", lambda: None
    )
    result = get_local_explanation.invoke({"instance": {}})
    assert "error" in result
    assert "instance_id" in result["error"]


def test_local_expl_image_with_instance_id(iris_record, monkeypatch):
    """Image modality with instance_id routes to ImageExplainer."""
    iris_record.modality = "image"

    explain_calls = []
    class MockImageExplainer:
        def explain(self, model, instance, **kwargs):
            explain_calls.append(("image", instance))
            return {
                "method": "gradcam",
                "heatmap_b64": "fake_b64",
                "overlay_b64": "fake_b64",
                "top_regions": [],
            }

    monkeypatch.setattr(
        "src.agent.tools.local_expl.tool.ImageExplainer", MockImageExplainer
    )
    import torch
    monkeypatch.setattr(
        "src.models.instance_store.load_tensor",
        lambda instance_id, **kwargs: torch.zeros((1, 3, 224, 224))
    )

    result = get_local_explanation.invoke({"instance": {"instance_id": "test-123"}})
    assert len(explain_calls) == 1
    assert "error" not in result


def test_local_expl_text_with_text_key(iris_record, monkeypatch):
    """Text modality with text key routes to TextExplainer."""
    iris_record.modality = "text"

    explain_calls = []
    class MockTextExplainer:
        def explain(self, model, instance, **kwargs):
            explain_calls.append(("text", instance))
            return {
                "method": "lime",
                "predicted_label": "class_0",
                "tokens": ["hello"],
                "weights": [0.5],
                "highlighted_text": "hello[0.500]",
            }

    monkeypatch.setattr(
        "src.agent.tools.local_expl.tool.TextExplainer", MockTextExplainer
    )

    result = get_local_explanation.invoke({"instance": {"text": "hello world"}})
    assert len(explain_calls) == 1
    assert result["tokens"] == ["hello"]


def test_local_explanation_unknown_modality_falls_back_to_tabular(
    iris_record, iris_metadata, monkeypatch
):
    iris_record.modality = "unknown"

    explain_calls = []

    class MockTabularExplainer:
        def explain(self, model, instance, **kwargs):
            explain_calls.append(("tabular", instance))
            return {
                "method": "shap",
                "feature_importances": {"a": 1.0},
                "top_positive": [],
                "top_negative": [],
            }

    monkeypatch.setattr(
        "src.agent.tools.local_expl.tool.TabularExplainer", MockTabularExplainer
    )

    result = get_local_explanation.invoke({"instance": {"a": 1.0}})

    assert len(explain_calls) == 1
    assert explain_calls[0][0] == "tabular"
    assert isinstance(result, dict)
