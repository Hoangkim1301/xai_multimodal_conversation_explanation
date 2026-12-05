import pickle

import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from src.agent.tools.why_not.tool import explain_why_not
from src.models import loader
from src.models import metadata as meta_module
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
    result = explain_why_not.invoke({"instance": {"x": 1}, "expected_label": "positive"})
    assert "error" in result
    assert "upload" in result["error"].lower()


# ── Modality-aware dispatch ──


def test_why_not_image_routes_to_gradcam(iris_record, monkeypatch):
    import numpy as np
    import torch

    iris_record.modality = "image"
    iris_record.classes = ["cat", "dog"]
    # Model favors index 0 (cat); expected label is dog (index 1)
    iris_record.model = lambda t: torch.tensor([[2.0, 0.5]])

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
    monkeypatch.setattr(
        "src.models.instance_store.load_image",
        lambda instance_id, **kwargs: np.zeros((40, 80, 3), dtype=np.uint8),
        raising=False,
    )

    captured = {}

    class MockImageExplainer:
        def explain(self, model, instance, **kwargs):
            captured["target_class"] = kwargs.get("target_class")
            captured["transform_info"] = kwargs.get("transform_info")
            captured["original_image"] = kwargs.get("original_image")
            return {
                "method": "gradcam",
                "heatmap_b64": "fake_heatmap",
                "overlay_b64": "fake_overlay",
                "top_regions": [],
            }

    monkeypatch.setattr("src.xai.image.ImageExplainer", MockImageExplainer)

    result = explain_why_not.invoke({"instance": {"instance_id": "i1"}, "expected_label": "dog"})

    assert "error" not in result, f"Error: {result.get('error')}"
    assert result["modality"] == "image"
    assert result["actual_prediction"] == "cat"
    assert result["expected_label"] == "dog"
    assert result["overlay_b64"] == "fake_overlay"
    assert captured["target_class"] == 1
    assert captured["transform_info"] == info.to_dict()
    assert captured["original_image"].shape == (40, 80, 3)
    assert result["preprocessing_applied"]["resize_applied"] is True


def test_why_not_image_missing_instance_id(iris_record):
    iris_record.modality = "image"
    result = explain_why_not.invoke({"instance": {}, "expected_label": "dog"})
    assert "error" in result
    assert "instance_id" in result["error"]


def test_why_not_text_routes_to_lime(iris_record, monkeypatch):
    import numpy as np

    iris_record.modality = "text"
    iris_record.classes = ["neg", "pos"]

    captured = {}

    class MockTextExplainer:
        def _build_predict_fn(self, model):
            return lambda texts: np.array([[0.8, 0.2]])  # actual = neg (idx 0)

        def explain(self, model, instance, **kwargs):
            captured["target_class"] = kwargs.get("target_class")
            return {
                "method": "lime",
                "tokens": ["good", "bad"],
                "weights": [0.5, -0.3],
                "highlighted_text": "good[0.5] bad[-0.3]",
            }

    monkeypatch.setattr("src.xai.text.TextExplainer", MockTextExplainer)

    result = explain_why_not.invoke({"instance": {"text": "good bad"}, "expected_label": "pos"})

    assert "error" not in result, f"Error: {result.get('error')}"
    assert result["modality"] == "text"
    assert result["actual_prediction"] == "neg"
    assert result["expected_label"] == "pos"
    assert captured["target_class"] == 1
    assert result["opposing_tokens"] == [{"token": "bad", "weight": -0.3}]
    assert result["supporting_tokens"] == [{"token": "good", "weight": 0.5}]


def test_why_not_text_empty_returns_error(iris_record):
    iris_record.modality = "text"
    result = explain_why_not.invoke({"instance": {"text": ""}, "expected_label": "pos"})
    assert "error" in result


# ── Label resolution for non-tabular models (_resolve_label_index) ──


class _FixedProbaTextExplainer:
    """Stands in for TextExplainer; records the target class passed to LIME."""

    captured: dict = {}

    def __init__(self, proba):
        self._proba = proba

    def _build_predict_fn(self, model):
        proba = self._proba
        return lambda texts: np.array([proba])

    def explain(self, model, instance, **kwargs):
        _FixedProbaTextExplainer.captured["target_class"] = kwargs.get("target_class")
        return {"method": "lime", "tokens": [], "weights": []}


def _patch_text_explainer(monkeypatch, proba):
    _FixedProbaTextExplainer.captured = {}
    monkeypatch.setattr("src.xai.text.TextExplainer", lambda: _FixedProbaTextExplainer(proba))
    return _FixedProbaTextExplainer.captured


def test_why_not_numeric_label_not_in_string_classes_returns_error(iris_record, monkeypatch):
    iris_record.modality = "text"
    iris_record.classes = ["good", "bad"]
    _patch_text_explainer(monkeypatch, [0.8, 0.2])

    result = explain_why_not.invoke({"instance": {"text": "good"}, "expected_label": "1"})

    assert "error" in result
    assert "not found" in result["error"]


def test_why_not_out_of_range_index_label_returns_error(iris_record, monkeypatch):
    iris_record.modality = "text"
    iris_record.classes = ["good", "bad"]
    _patch_text_explainer(monkeypatch, [0.8, 0.2])

    result = explain_why_not.invoke({"instance": {"text": "good"}, "expected_label": "5"})

    assert "error" in result
    assert "not found" in result["error"]


def test_why_not_valid_string_label_resolves_to_its_class_index(iris_record, monkeypatch):
    iris_record.modality = "text"
    iris_record.classes = ["good", "bad"]
    captured = _patch_text_explainer(monkeypatch, [0.8, 0.2])

    result = explain_why_not.invoke({"instance": {"text": "good"}, "expected_label": "bad"})

    assert "error" not in result, f"Error: {result.get('error')}"
    assert captured["target_class"] == 1


def test_why_not_numeric_class_labels_resolve_by_class_value(iris_record, monkeypatch):
    iris_record.modality = "text"
    iris_record.classes = ["0", "1", "2"]
    captured = _patch_text_explainer(monkeypatch, [0.8, 0.1, 0.1])

    result = explain_why_not.invoke({"instance": {"text": "hi"}, "expected_label": "1"})

    assert "error" not in result, f"Error: {result.get('error')}"
    assert captured["target_class"] == 1
    assert result["expected_label"] == "1"


def test_why_not_integer_label_is_index_only_when_no_classes_known(iris_record, monkeypatch):
    iris_record.modality = "text"
    iris_record.classes = None
    captured = _patch_text_explainer(monkeypatch, [0.8, 0.1, 0.1])

    result = explain_why_not.invoke({"instance": {"text": "hi"}, "expected_label": "2"})

    assert "error" not in result, f"Error: {result.get('error')}"
    assert captured["target_class"] == 2
