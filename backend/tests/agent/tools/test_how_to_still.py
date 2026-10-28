import pickle

import pytest
from sklearn.datasets import load_iris
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from src.agent.tools.how_to_still.tool import explain_how_to_still_be_this
from src.models import loader
from src.models import metadata as meta_module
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


def test_how_to_still_text_empty_returns_error(text_record, text_metadata):
    result = explain_how_to_still_be_this.invoke({"instance": {"text": ""}})
    assert "error" in result
    assert "provide text" in result["error"].lower()


@pytest.mark.parametrize("include_borderline", [True, False])
@pytest.mark.parametrize("boundary_positives", [51, 65])
def test_synonym_stability_with_real_classifier(
    text_record, monkeypatch, include_borderline, boundary_positives
):
    from nltk.corpus import wordnet
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.pipeline import Pipeline
    from src.xai.text_stability import synonym_edits

    original = "great movie wonderful acting"
    strong = "great movie marvelous acting"
    borderline = "great movie wondrous acting"
    text_record.model = Pipeline(
        [
            ("vec", CountVectorizer(vocabulary=["wonderful", "marvelous", "wondrous"])),
            ("clf", DecisionTreeClassifier(random_state=0)),
        ]
    )
    texts, labels = [], []
    for sentence, positives in [
        (original, 90),
        (strong, 90),
        (borderline, boundary_positives),
        ("bad movie awful acting", 10),
    ]:
        texts.extend([sentence] * 100)
        labels.extend(["pos"] * positives + ["neg"] * (100 - positives))
    text_record.model.fit(texts, labels)
    assert synonym_edits(original, strong, {2}, wordnet)
    assert synonym_edits(original, borderline, {2}, wordnet)
    calls = []

    class Generator:
        def generate(self, text, prompts, control_codes=None):
            assert control_codes == ("lexical",)
            calls.append(prompts)
            return [
                strong,
                borderline,
                "great movie awful acting",
                "great movie fantastic acting",
                original,
            ]

    def get_generator(config):
        assert config.control_codes == ("lexical",)
        return Generator()

    monkeypatch.setattr("src.xai.text_stability.get_generator", get_generator)
    result = explain_how_to_still_be_this.invoke(
        {
            "instance": {"text": original},
            "include_borderline": include_borderline,
        }
    )
    assert "error" not in result, result
    assert result["method"] == "lime_polyjuice_synonym_stability"
    assert result["stable_cases"][0]["text"] == strong
    assert result["stable_cases"][0]["current_class_probability"] == 0.9
    assert result["stable_cases"][0]["prediction_margin"] == 0.8
    assert result["stable_cases"][0]["same_label_verified"]
    assert all(item["text"] != original for item in result["stable_cases"])
    assert all(item["text"] != "great movie fantastic acting" for item in result["stable_cases"])
    if include_borderline and boundary_positives == 51:
        assert result["borderline_cases"][0]["text"] == borderline
        assert result["borderline_cases"][0]["prediction_margin"] == 0.02
    elif include_borderline:
        assert result["borderline_cases"] == []
        assert result["closest_to_boundary_cases"][0]["text"] == borderline
        assert result["closest_to_boundary_cases"][0]["prediction_margin"] == 0.3
    else:
        assert result["borderline_cases"] == []
        assert result["closest_to_boundary_cases"] == []
        assert len(calls) == 1
