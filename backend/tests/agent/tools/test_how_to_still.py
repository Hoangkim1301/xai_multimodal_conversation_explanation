import pickle

import pytest
from sklearn.datasets import load_iris
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from src.agent.tools.how_to_still.tool import explain_how_to_still_be_this
from src.models import loader, metadata as meta_module
from src.models.metadata import DatasetMetadata, FeatureSpec, ModelMetadata
from src.models.text import TextClassificationPipeline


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
def text_record(tmp_path):
    model = TextClassificationPipeline(
        [
            ("vec", TfidfVectorizer()),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )
    model.fit(
        [
            "great movie wonderful acting",
            "excellent helpful support",
            "awful terrible service",
            "bad refund complaint",
        ],
        ["pos", "pos", "neg", "neg"],
    )
    path = tmp_path / "text.pkl"
    path.write_bytes(pickle.dumps(model))
    record = loader.load_model(path)
    loader.register(record)
    return record


@pytest.fixture
def text_metadata(text_record):
    meta = ModelMetadata(
        name="Sentiment classifier",
        dataset=DatasetMetadata(
            name="Reviews",
            feature_specs=[],
            target_classes=["neg", "pos"],
        ),
    )
    meta_module.store(text_record.model_id, meta)
    return meta


def test_how_to_still_returns_stable_and_sensitive(iris_record, iris_metadata):
    result = explain_how_to_still_be_this.invoke(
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
    assert "current_prediction" in result
    assert isinstance(result["stable_features"], list)
    assert isinstance(result["sensitive_features"], list)


def test_how_to_still_has_current_prediction(iris_record, iris_metadata):
    result = explain_how_to_still_be_this.invoke(
        {
            "instance": {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
            }
        }
    )
    assert result["current_prediction"] in iris_record.classes


def test_how_to_still_no_model_loaded_returns_error():
    result = explain_how_to_still_be_this.invoke({"instance": {"x": 1}})
    assert "error" in result
    assert "upload" in result["error"].lower()


@pytest.mark.parametrize(
    ("borderline_probabilities", "is_true_borderline"),
    [([0.49, 0.51], True), ([0.35, 0.65], False)],
)
def test_how_to_still_text_returns_stability_guidance(
    text_record,
    text_metadata,
    monkeypatch,
    borderline_probabilities,
    is_true_borderline,
):
    def predict_fn(texts):
        probabilities = {
            "great movie wonderful acting": [0.1, 0.9],
            "great movie wonderful performance": [0.1, 0.9],
            "okay movie wonderful acting": borderline_probabilities,
        }
        return [probabilities[text] for text in texts]

    monkeypatch.setattr(
        "src.agent.tools.how_to_still.tool.TextExplainer._build_predict_fn",
        lambda self, model: predict_fn,
    )
    monkeypatch.setattr(
        "src.agent.tools.how_to_still.tool.TextExplainer.explain",
        lambda self, *args, **kwargs: {
            "tokens": ["great", "movie", "wonderful", "acting"],
            "weights": [0.8, 0.2, 0.4, 0.05],
        },
    )
    monkeypatch.setattr(
        "src.agent.tools.how_to_still.tool._extract_target_vocabulary",
        lambda *args, **kwargs: [{"word": "okay", "weight": 0.01}],
    )

    responses = iter(
        [
            {
                "candidates": [
                    {
                        "text": "great movie wonderful performance",
                        "case": "stable",
                    },
                    {"text": "okay movie wonderful acting", "case": "borderline"},
                ]
            },
            {"accepted_candidate_ids": [0, 1]},
        ]
    )

    class FakeLLM:
        def invoke(self, messages, config=None):
            return type(
                "Response",
                (),
                {"content": __import__("json").dumps(next(responses))},
            )()

    monkeypatch.setattr(
        "src.agent.tools.how_to_be.tool.create_llm",
        lambda **kwargs: FakeLLM(),
    )

    result = explain_how_to_still_be_this.invoke(
        {"instance": {"text": "great movie wonderful acting"}}
    )
    assert "error" not in result, f"Error: {result.get('error')}"
    assert result["modality"] == "text"
    assert result["current_prediction"] == "pos"
    assert result["method"] == "verified_text_stability"
    assert isinstance(result["stable_features"], list)
    assert isinstance(result["sensitive_features"], list)
    assert result["stable_cases"][0]["text"] == "great movie wonderful performance"
    assert result["stable_cases"][0]["prediction_margin"] == 0.8
    if is_true_borderline:
        assert result["borderline_cases"][0]["text"] == "okay movie wonderful acting"
        assert result["borderline_cases"][0]["prediction_margin"] == 0.02
        assert result["closest_to_boundary_cases"] == []
    else:
        assert result["borderline_cases"] == []
        assert result["closest_to_boundary_cases"][0]["text"] == (
            "okay movie wonderful acting"
        )
        assert result["closest_to_boundary_cases"][0]["prediction_margin"] == 0.3


def test_how_to_still_text_empty_returns_error(text_record, text_metadata):
    result = explain_how_to_still_be_this.invoke({"instance": {"text": ""}})
    assert "error" in result
    assert "provide text" in result["error"].lower()
