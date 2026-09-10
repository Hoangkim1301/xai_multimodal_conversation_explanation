import pickle

import pytest
from sklearn.datasets import load_iris
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from src.agent.tools.how_to_be.tool import explain_how_to_be_that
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


def test_how_to_be_returns_counterfactuals(iris_record, iris_metadata):
    result = explain_how_to_be_that.invoke(
        {
            "instance": {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
            },
            "target_label": "virginica",
        }
    )
    assert "error" not in result
    assert "original_prediction" in result
    assert "target_label" in result
    assert "counterfactuals" in result
    assert "method" in result


def test_how_to_be_includes_original_and_target(iris_record, iris_metadata):
    result = explain_how_to_be_that.invoke(
        {
            "instance": {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
            },
            "target_label": "virginica",
        }
    )
    assert result["target_label"] == "virginica"
    assert result["original_prediction"] != result["target_label"]


def test_how_to_be_no_model_loaded_returns_error():
    result = explain_how_to_be_that.invoke(
        {"instance": {"x": 1}, "target_label": "positive"}
    )
    assert "error" in result
    assert "upload" in result["error"].lower()


def test_how_to_be_text_returns_counterfactual_guidance(
    text_record, text_metadata, monkeypatch
):
    # Display labels can differ from the classifier's internal class values.
    text_record.classes = ["World", "Sports"]

    class NoEntities:
        def recognize(self, text):
            return []

    class FakePolyjuice:
        def generate(self, original, blanked_sentences):
            assert blanked_sentences
            return [
                "great wonderful service today for customers in local area now",
                "awful terrible nonsense today for customers in the local area now",
            ]

    monkeypatch.setattr(
        "src.xai.text_counterfactual.get_entity_recognizer",
        lambda *args: NoEntities(),
    )
    monkeypatch.setattr(
        "src.xai.text_counterfactual.get_generator",
        lambda *args: FakePolyjuice(),
    )

    result = explain_how_to_be_that.invoke(
        {
            "instance": {
                "text": "awful terrible service today for customers in the local area now"
            },
            "target_label": "Sports",
        }
    )
    assert "error" not in result, f"Error: {result.get('error')}"
    assert result["modality"] == "text"
    assert result["original_prediction"] == "World"
    assert result["target_label"] == "Sports"
    assert result["counterfactuals"]
    assert result["method"] == "lime_polyjuice_ner"
    candidate = result["counterfactuals"][0]
    assert candidate["text"] == (
        "great wonderful service today for customers in local area now"
    )
    assert result["new_sentences"] == [candidate["text"]]
    assert candidate["predicted_label"] == "Sports"
    assert candidate["changed_token_count"] == 3
    assert candidate["entity_preservation_verified"] is True
    assert candidate["target_class_verified"] is True
    assert candidate["replacements"] == [
        {
            "operation": "replace",
            "position": 0,
            "original": "awful terrible",
            "replacement": "great wonderful",
        },
        {
            "operation": "delete",
            "position": 7,
            "original": "the",
            "replacement": "",
        },
    ]


def test_how_to_be_text_rejects_changed_named_entity(
    text_record, text_metadata, monkeypatch
):
    from src.xai.text_counterfactual import Entity

    class Countries:
        def recognize(self, text):
            entities = []
            for country in ("India", "Iran"):
                start = text.find(country)
                if start >= 0:
                    entities.append(Entity(country, "GPE", start, start + len(country)))
            return entities

    class FakePolyjuice:
        def generate(self, original, blanked_sentences):
            return [
                "Iran great wonderful service today",
                "India great wonderful service today",
            ]

    monkeypatch.setattr(
        "src.xai.text_counterfactual.get_entity_recognizer",
        lambda *args: Countries(),
    )
    monkeypatch.setattr(
        "src.xai.text_counterfactual.get_generator",
        lambda *args: FakePolyjuice(),
    )

    result = explain_how_to_be_that.invoke(
        {
            "instance": {"text": "India awful terrible service today"},
            "target_label": "pos",
        }
    )

    assert "error" not in result
    assert result["new_sentences"] == ["India great wonderful service today"]
    assert result["candidate_generation_summary"]["rejected_for_entity_change"] == 1
    assert result["protected_entities"][0]["text"] == "India"


def test_how_to_be_text_unknown_target_returns_error(text_record, text_metadata):
    result = explain_how_to_be_that.invoke(
        {
            "instance": {"text": "awful terrible service"},
            "target_label": "missing",
        }
    )
    assert "error" in result
    assert "not found" in result["error"].lower()
