import pickle

import pytest
from sklearn.datasets import load_iris
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from src.agent.tools.how_to_be.tool import explain_how_to_be_that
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
    result = explain_how_to_be_that.invoke({"instance": {"x": 1}, "target_label": "positive"})
    assert "error" in result
    assert "upload" in result["error"].lower()


def test_how_to_be_text_returns_counterfactual_guidance(text_record, text_metadata, monkeypatch):
    # Display labels can differ from the classifier's internal class values.
    text_record.classes = ["World", "Sports"]

    def forbid_llm(*args, **kwargs):
        raise AssertionError("Counterfactual generation must not call the conversational LLM")

    monkeypatch.setattr("src.agent.llm_factory.create_llm", forbid_llm)

    class NoEntities:
        def recognize(self, text):
            return []

    class FakePolyjuice:
        def generate(self, original, blanked_sentences, **kwargs):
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
    assert any(
        item["token"] == "awful"  # noqa: S105 - text token, not a credential
        and item["weight"] > 0
        for item in result["original_class_terms"]
    )
    assert result["suggested_replacements"]
    for suggestion in result["suggested_replacements"]:
        assert suggestion["confidence_gain"] > 0
        row = text_record.model.predict_proba([suggestion["tested_text"]])[0]
        assert suggestion["target_probability"] == round(float(row[1]), 4)
        assert suggestion["target_class_verified"] == (int(row.argmax()) == 1)
    assert result["counterfactuals"]
    assert result["method"] == "lime_polyjuice_ner"
    assert result["candidate_generation_summary"]["search_rounds"] == 1
    candidate = result["counterfactuals"][0]
    assert candidate["feature_changes"] == {}
    assert candidate["text"] == ("great wonderful service today for customers in local area now")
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


def test_how_to_be_text_rejects_changed_named_entity(text_record, text_metadata, monkeypatch):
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
        def generate(self, original, blanked_sentences, **kwargs):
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
    assert result["candidate_attempts"] == []
    assert result["candidate_generation_summary"]["attempts_returned"] == 0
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


def test_text_search_expands_only_after_small_edits_fail(text_record, monkeypatch):
    text_record.model.fit(
        ["awful terrible boring dreadful movie", "great excellent wonderful enjoyable movie"],
        ["neg", "pos"],
    )
    original = "awful terrible boring dreadful movie in the local theater today"
    replacement = "great excellent wonderful enjoyable movie in the local theater today"
    calls = []

    class NoEntities:
        def recognize(self, text):
            return []

    class Generator:
        def generate(self, text, prompts, **kwargs):
            calls.append(prompts)
            if len(calls) == 1:
                return [original]
            assert len(prompts) <= 2
            assert all(1 <= prompt.count("[BLANK]") <= 5 for prompt in prompts)
            assert "[BLANK]" in prompts
            return [replacement]

    monkeypatch.setattr(
        "src.xai.text_counterfactual.get_entity_recognizer", lambda *args: NoEntities()
    )
    monkeypatch.setattr("src.xai.text_counterfactual.get_generator", lambda *args: Generator())
    result = explain_how_to_be_that.invoke({"instance": {"text": original}, "target_label": "pos"})

    assert "error" not in result, result
    assert len(calls) == 2
    assert result["new_sentences"] == [replacement]
    assert result["counterfactuals"][0]["target_class_verified"]
    assert result["candidate_generation_summary"]["search_rounds"] == 2


def test_short_search_retries_after_no_flip(text_record, monkeypatch):
    text_record.model.fit(["awful service", "excellent service"], ["neg", "pos"])
    calls = []

    class NoEntities:
        def recognize(self, text):
            return []

    class Generator:
        def generate(self, text, prompts, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                return [text]
            return ["excellent service"]

    monkeypatch.setattr(
        "src.xai.text_counterfactual.get_entity_recognizer", lambda *args: NoEntities()
    )
    monkeypatch.setattr("src.xai.text_counterfactual.get_generator", lambda *args: Generator())
    result = explain_how_to_be_that.invoke(
        {
            "instance": {"text": "awful service"},
            "target_label": "pos",
        }
    )
    assert "error" not in result, result
    assert result["new_sentences"] == ["excellent service"]
    assert result["counterfactuals"][0]["changed_token_count"] == 1
    assert len(calls) == 2


def test_short_phrase_retry_is_not_discarded_as_already_tried(text_record, monkeypatch):
    text_record.model.fit(["awful terrible boring", "great excellent wonderful"], ["neg", "pos"])
    calls = []

    class NoEntities:
        def recognize(self, text):
            return []

    class Generator:
        def generate(self, source, prompts, **kwargs):
            calls.append(prompts)
            if len(calls) == 1:
                assert "[BLANK] [BLANK] [BLANK] today" in prompts
                return []
            assert "[BLANK] today" in prompts
            return ["great excellent wonderful today"]

    monkeypatch.setattr(
        "src.xai.text_counterfactual.get_entity_recognizer", lambda *args: NoEntities()
    )
    monkeypatch.setattr("src.xai.text_counterfactual.get_generator", lambda *args: Generator())
    result = explain_how_to_be_that.invoke(
        {
            "instance": {"text": "awful terrible boring today"},
            "target_label": "pos",
        }
    )
    assert "error" not in result, result
    assert len(calls) == 2
    assert result["new_sentences"] == ["great excellent wonderful today"]


def test_failed_text_search_returns_five_best_rejected_attempts(text_record, monkeypatch):
    class NoEntities:
        def recognize(self, text):
            return []

    class Generator:
        def generate(self, source, prompts, **kwargs):
            return [f"awful terrible service attempt {index}" for index in range(12)]

    monkeypatch.setattr(
        "src.xai.text_counterfactual.get_entity_recognizer", lambda *args: NoEntities()
    )
    monkeypatch.setattr("src.xai.text_counterfactual.get_generator", lambda *args: Generator())
    result = explain_how_to_be_that.invoke(
        {
            "instance": {"text": "awful terrible service"},
            "target_label": "pos",
        }
    )
    assert "error" not in result, result
    assert result["counterfactuals"] == []
    assert len(result["candidate_attempts"]) == 5
    assert result["candidate_generation_summary"]["attempts_returned"] == 5
    probabilities = [item["target_probability"] for item in result["candidate_attempts"]]
    assert probabilities == sorted(probabilities, reverse=True)
    for attempt in result["candidate_attempts"]:
        assert attempt["status"] == "rejected"
        assert attempt["predicted_label"] == "neg"
        assert attempt["rejection_reasons"] == ["target_label_not_reached"]
        assert 0 <= attempt["target_probability"] <= 1


def test_text_search_refines_classifier_improving_seed(text_record, monkeypatch):
    text_record.model.fit(
        ["awful terrible boring dreadful movie", "great excellent wonderful enjoyable movie"],
        ["neg", "pos"],
    )
    original = "awful terrible boring dreadful movie in the local theater today"
    seed = "great terrible boring dreadful movie in the local theater today"
    target = "great excellent wonderful enjoyable movie in the local theater today"
    calls = []

    class NoEntities:
        def recognize(self, text):
            return []

    class Generator:
        def generate(self, source, prompts, **kwargs):
            calls.append(source)
            if len(calls) == 1:
                return [seed]
            if len(calls) == 2:
                return []
            assert source == seed
            assert len(prompts) <= 2
            return [target, "great excellent wonderful enjoyable film at another venue tomorrow"]

    monkeypatch.setattr(
        "src.xai.text_counterfactual.get_entity_recognizer", lambda *args: NoEntities()
    )
    monkeypatch.setattr("src.xai.text_counterfactual.get_generator", lambda *args: Generator())
    result = explain_how_to_be_that.invoke({"instance": {"text": original}, "target_label": "pos"})

    assert "error" not in result, result
    assert calls == [original, original, seed]
    assert target in result["new_sentences"]
    assert (
        "great excellent wonderful enjoyable film at another venue tomorrow"
        in result["new_sentences"]
    )
    target_result = next(item for item in result["counterfactuals"] if item["text"] == target)
    assert target_result["changed_token_count"] == 4


def test_text_rewrites_rank_confidence_without_minimal_edit_preference(text_record, monkeypatch):
    candidates = ["great movie", "great excellent wonderful helpful support acting movie"]

    class NoEntities:
        def recognize(self, text):
            return []

    class Generator:
        def generate(self, source, prompts, **kwargs):
            return candidates

    monkeypatch.setattr(
        "src.xai.text_counterfactual.get_entity_recognizer", lambda *args: NoEntities()
    )
    monkeypatch.setattr("src.xai.text_counterfactual.get_generator", lambda *args: Generator())
    result = explain_how_to_be_that.invoke(
        {"instance": {"text": "awful service"}, "target_label": "pos"}
    )
    assert "error" not in result, result
    assert result["new_sentences"][0] == candidates[1]
    assert (
        result["counterfactuals"][0]["changed_token_count"]
        > result["counterfactuals"][1]["changed_token_count"]
    )


def test_text_search_explores_second_improving_seed(text_record, monkeypatch):
    original = "awful terrible boring dreadful movie"
    target = "great excellent wonderful enjoyable movie"
    seeds = ["great terrible boring dreadful movie", "awful excellent boring dreadful movie"]
    text_record.model.fit([original, target], ["neg", "pos"])
    assert all(text_record.model.predict([seed])[0] == "neg" for seed in seeds)
    calls = []

    class NoEntities:
        def recognize(self, text):
            return []

    class Generator:
        def generate(self, source, prompts, **kwargs):
            calls.append(source)
            if len(calls) == 1:
                return seeds
            if len(calls) == 2:
                return []
            # Only the second branch succeeds: greedy refinement misses it.
            return [target] if source == seeds[1] else []

    monkeypatch.setattr(
        "src.xai.text_counterfactual.get_entity_recognizer", lambda *args: NoEntities()
    )
    monkeypatch.setattr("src.xai.text_counterfactual.get_generator", lambda *args: Generator())
    result = explain_how_to_be_that.invoke({"instance": {"text": original}, "target_label": "pos"})
    assert "error" not in result, result
    assert result["new_sentences"] == [target]
    assert set(calls[2:]) == set(seeds)
    assert result["candidate_generation_summary"]["refinement_seeds"] == 2
    assert result["candidate_generation_summary"]["generation_calls"] == 4


def test_how_to_be_image_runs_vcece(tmp_path, monkeypatch):
    import numpy as np
    import torch
    from PIL import Image
    from src.config.settings import settings
    from src.models import instance_store
    from src.models.loader import ModelRecord

    class BrightnessClassifier(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            mean_val = x.float().mean(dim=(1, 2, 3))
            return torch.stack([(0.5 - mean_val) * 6.0, (mean_val - 0.5) * 6.0], dim=1)

    record = ModelRecord(
        model_id="cats_dogs_img",
        model=BrightnessClassifier(),
        framework="torch",
        model_type="classifier",
        modality="image",
        path=tmp_path / "cats_dogs.pt",
        classes=["Cat", "Dog"],
        n_classes=2,
        preprocessing={"size": [32, 32], "color_mode": "rgb", "resize_mode": "letterbox"},
    )
    monkeypatch.setattr(settings, "upload_dir", str(tmp_path))
    monkeypatch.setattr(settings, "instance_upload_dir", str(tmp_path / "instances"))
    monkeypatch.setattr(settings, "vcece_variant", "v_cece_vlm")
    loader.register(record)

    img_path = instance_store.get_instances_dir() / "dark_cat.png"
    Image.fromarray(np.full((32, 32, 3), 20, dtype=np.uint8), mode="RGB").save(img_path)
    inst = instance_store.InstanceRecord(
        instance_id="inst-vcece",
        instance_type="image",
        path=img_path,
        original_name="dark_cat.png",
        mime_type="image/png",
        thread_id="t-vcece",
    )
    instance_store.replace_for_thread(inst)

    from src.xai.vcece import VCECEExplainer

    def fake_vlm_query(prompt: str, image: Image.Image) -> str:
        if "source_concepts" in prompt:
            return '{"source_concepts": ["cat", "whiskers"], "target_concepts": ["dog", "collar"]}'
        return "natural background"

    def fake_diffusion_edit(
        image: Image.Image,
        detection_prompt: str,
        positive_prompt: str,
        attribution_mask: Image.Image | None = None,
    ):
        edited = Image.fromarray(np.full(image.size[::-1] + (3,), 230, dtype=np.uint8), mode="RGB")
        mask = Image.new("L", image.size, 255)
        return edited, mask

    monkeypatch.setattr(VCECEExplainer, "_effective_vlm_fn", lambda self: fake_vlm_query)
    monkeypatch.setattr(VCECEExplainer, "_resolve_editor", lambda self: fake_diffusion_edit)

    result = explain_how_to_be_that.invoke(
        {
            "instance": {
                "instance_id": inst.instance_id,
            },
            "target_label": "Dog",
        }
    )

    assert "error" not in result, result
    assert result["modality"] == "image"
    assert result["method"] == "v_cece_vlm"
    assert result["original_prediction"] == "Cat"
    assert result["target_label"] == "Dog"
    assert result["counterfactual_status"] == "candidates_found"
    assert result["counterfactuals"][0]["predicted_label"] == "Dog"
    assert result["conceptual_edits"]["concept_extraction_source"] == "vlm"
    assert result["conceptual_edits"]["substitutions"]
    assert result["edit_steps"][-1]["flipped"] is True


def test_how_to_be_image_unknown_ordering_returns_error(tmp_path, monkeypatch):
    """LLM-supplied variant/ordering values must come back as an error result, not raise."""
    import numpy as np
    import torch
    from PIL import Image
    from src.config.settings import settings
    from src.models import instance_store
    from src.models.loader import ModelRecord

    class BrightnessClassifier(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            mean_val = x.float().mean(dim=(1, 2, 3))
            return torch.stack([(0.5 - mean_val) * 6.0, (mean_val - 0.5) * 6.0], dim=1)

    record = ModelRecord(
        model_id="cats_dogs_img",
        model=BrightnessClassifier(),
        framework="torch",
        model_type="classifier",
        modality="image",
        path=tmp_path / "cats_dogs.pt",
        classes=["Cat", "Dog"],
        n_classes=2,
        preprocessing={"size": [32, 32], "color_mode": "rgb", "resize_mode": "letterbox"},
    )
    monkeypatch.setattr(settings, "upload_dir", str(tmp_path))
    monkeypatch.setattr(settings, "instance_upload_dir", str(tmp_path / "instances"))
    loader.register(record)

    img_path = instance_store.get_instances_dir() / "dark_cat.png"
    Image.fromarray(np.full((32, 32, 3), 20, dtype=np.uint8), mode="RGB").save(img_path)
    instance_store.replace_for_thread(
        instance_store.InstanceRecord(
            instance_id="inst-bad-order",
            instance_type="image",
            path=img_path,
            original_name="dark_cat.png",
            mime_type="image/png",
            thread_id="t-bad-order",
        )
    )

    for bad in ({"ordering": "sideways"}, {"variant": "v_cece_magic"}):
        result = explain_how_to_be_that.invoke(
            {"instance": {"instance_id": "inst-bad-order", **bad}, "target_label": "Dog"}
        )
        assert result["modality"] == "image"
        assert "Unsupported V-CECE" in result["error"]
