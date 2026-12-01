"""Unit tests for the faithful V-CECE implementation (NeurIPS 2025) and variants."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image
from src.xai.vcece import (
    VCECEConceptError,
    VCECEConfig,
    VCECEError,
    VCECEExplainer,
    compute_global_concept_importance,
    concept_distance,
    deletion_cost,
    find_conceptual_edits,
    insertion_cost,
    match_detected_concepts,
    order_conceptual_edits,
    resolve_noun_synset,
    retrieve_closest_reference,
    substitution_cost,
)


class _MeanBrightnessClassifier(torch.nn.Module):
    """Toy binary image classifier: dark -> Cat (0), bright -> Dog (1)."""

    def __init__(self):
        super().__init__()
        self.classes_ = ["Cat", "Dog"]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean_val = x.float().mean(dim=(1, 2, 3))
        cat_logit = (0.5 - mean_val) * 6.0
        dog_logit = (mean_val - 0.5) * 6.0
        return torch.stack([cat_logit, dog_logit], dim=1)


def test_wordnet_shortest_path_distance_and_strict_resolution():
    cat_syn = resolve_noun_synset("cat")
    dog_syn = resolve_noun_synset("dog")
    car_syn = resolve_noun_synset("car")

    assert substitution_cost(cat_syn, cat_syn) == 0.0
    d_cat_dog = substitution_cost(cat_syn, dog_syn)
    d_cat_car = substitution_cost(cat_syn, car_syn)
    assert 0.0 < d_cat_dog < d_cat_car

    assert insertion_cost(dog_syn) == float(dog_syn.min_depth())
    assert deletion_cost(cat_syn) == float(cat_syn.min_depth())

    dist, meta = concept_distance("pointed ears", "floppy ears")
    assert dist == 0.0  # both disambiguate to ear.n.01
    assert meta["source_synset"] == meta["target_synset"]

    # Must fail explicitly rather than falling back to string stems
    try:
        resolve_noun_synset("zzzznonexistentconceptxxxx")
        raise AssertionError("Expected VCECEConceptError for non-WordNet term")
    except VCECEConceptError:
        pass


def test_augmented_hungarian_matching_jointly_optimizes_sub_del_ins():
    # cat <-> dog has small shortest_path_distance (4) compared to del(cat) + ins(dog) (> 20),
    # so the augmented (m+n)x(m+n) matrix chooses substitution.
    plan = find_conceptual_edits(["cat", "whiskers"], ["dog"])
    assert len(plan["substitutions"]) == 1
    assert plan["substitutions"][0]["from"] == "cat"
    assert plan["substitutions"][0]["to"] == "dog"
    assert plan["removals"] == ["whiskers"]
    assert plan["additions"] == []
    expected_total = plan["substitutions"][0]["cost"] + plan["removal_details"][0]["cost"]
    assert abs(plan["total_cost"] - expected_total) < 1e-6


def test_reference_retrieval_and_empirical_global_importance():
    reference_dataset = [
        {"image_id": "cat_1", "concepts": ["cat", "whiskers", "sofa"], "label": "Cat"},
        {"image_id": "cat_2", "concepts": ["cat", "whiskers", "rug"], "label": "Cat"},
        {"image_id": "dog_far", "concepts": ["dog", "truck", "skyscraper"], "label": "Dog"},
        {"image_id": "dog_close", "concepts": ["dog", "collar", "sofa"], "label": "Dog"},
    ]
    best_ref, plan = retrieve_closest_reference(
        ["cat", "whiskers", "sofa"], reference_dataset, target_label="Dog"
    )
    assert best_ref["image_id"] == "dog_close"
    assert "sofa" in plan["preserved"]

    global_imp = compute_global_concept_importance(
        reference_dataset, source_label="Cat", target_label="Dog"
    )
    # "dog" and "collar" are consistently added (+1.0); "cat" and "whiskers" are removed (-1.0)
    assert global_imp["dog"] > 0
    assert global_imp["cat"] < 0
    assert global_imp["whiskers"] < 0


def test_global_local_ordering_has_no_fixed_substitution_priority():
    plan = find_conceptual_edits(["cat", "whiskers"], ["dog", "collar"])
    # Give pure addition/removal higher global importance magnitude than the substitution concepts
    global_imp = {"collar": 0.95, "whiskers": -0.90, "dog": 0.40, "cat": -0.35}
    ordered = order_conceptual_edits(
        plan,
        source_label="Cat",
        target_label="Dog",
        ordering="global_local",
        global_importance=global_imp,
    )
    assert ordered[0]["target_concept"] == "collar"
    assert ordered[1]["source_concept"] == "whiskers"


def test_local_ordering_queries_vlm_at_each_step_and_tracks_step_vs_cumulative_gain():
    model = _MeanBrightnessClassifier()
    dark_img = Image.fromarray(np.full((24, 24, 3), 20, dtype=np.uint8), mode="RGB")
    tensor = torch.full((1, 3, 24, 24), 20.0 / 255.0, dtype=torch.float32)

    vlm_calls: list[str] = []

    def mock_vlm(prompt: str, image: Image.Image) -> str:
        vlm_calls.append(prompt)
        if len(vlm_calls) == 1:
            return "['remove', 'whiskers', 'carpet']"
        return "['replace', 'cat', 'dog']"

    edit_Brightness = [110, 230]

    def mock_editor(
        image: Image.Image,
        detection_prompt: str,
        positive_prompt: str,
        attribution_mask: Image.Image | None = None,
    ) -> tuple[Image.Image, Image.Image]:
        val = edit_Brightness[min(len(vlm_calls) - 1, len(edit_Brightness) - 1)]
        edited = Image.fromarray(np.full(image.size[::-1] + (3,), val, dtype=np.uint8), mode="RGB")
        mask = Image.new("L", image.size, 255)
        return edited, mask

    explainer = VCECEExplainer(
        config=VCECEConfig(variant="v_cece", ordering="local"),
        editor=mock_editor,
        vlm_fn=mock_vlm,
    )
    result = explainer.explain(
        model,
        tensor,
        target_label="Dog",
        class_labels=["Cat", "Dog"],
        original_image=dark_img,
        source_concepts=["cat", "whiskers"],
        reference_dataset=[
            {"image_id": "ref_dog", "concepts": ["dog"], "label": "Dog"},
        ],
    )

    assert "error" not in result, result
    assert result["counterfactual_status"] == "candidates_found"
    assert len(vlm_calls) == 2
    assert len(result["edit_steps"]) == 2

    step1, step2 = result["edit_steps"]
    assert step1["flipped"] is False
    assert step2["flipped"] is True
    # Verify individual step gain vs cumulative gain are distinct in step 2
    assert step1["step_confidence_gain"] == step1["cumulative_confidence_gain"]
    assert step2["cumulative_confidence_gain"] > step2["step_confidence_gain"] > 0
    assert (
        abs(
            (step1["step_confidence_gain"] + step2["step_confidence_gain"])
            - step2["cumulative_confidence_gain"]
        )
        < 1e-3
    )


def test_no_conceptual_edits_and_generator_unavailable_do_not_invent_fallbacks():
    model = _MeanBrightnessClassifier()
    dark_img = Image.fromarray(np.full((16, 16, 3), 20, dtype=np.uint8), mode="RGB")
    tensor = torch.full((1, 3, 16, 16), 20.0 / 255.0, dtype=torch.float32)

    # 1. Identical concepts -> no_conceptual_edits (never invents a fake replacement)
    same_res = VCECEExplainer(VCECEConfig(variant="v_cece")).explain(
        model,
        tensor,
        target_label="Dog",
        class_labels=["Cat", "Dog"],
        original_image=dark_img,
        source_concepts=["animal"],
        target_concepts=["animal"],
    )
    assert same_res["counterfactual_status"] == "no_conceptual_edits"
    assert same_res["edit_steps"] == []

    # 2. No generator configured -> generator_unavailable (never runs pixel perturbations)
    no_gen = VCECEExplainer(VCECEConfig(variant="v_cece")).explain(
        model,
        tensor,
        target_label="Dog",
        class_labels=["Cat", "Dog"],
        original_image=dark_img,
        source_concepts=["cat"],
        target_concepts=["dog"],
    )
    assert no_gen["counterfactual_status"] == "generator_unavailable"
    assert "error" in no_gen
    assert no_gen["conceptual_edits"]["substitutions"][0]["from"] == "cat"
    assert no_gen["edit_steps"] == []


def test_json_local_step_retry_and_strict_repro_mode():
    model = _MeanBrightnessClassifier()
    dark_img = Image.fromarray(np.full((16, 16, 3), 20, dtype=np.uint8), mode="RGB")
    tensor = torch.full((1, 3, 16, 16), 20.0 / 255.0, dtype=torch.float32)

    # 1. Strict v_cece_repro rejects modified diffusion parameters or unpinned VLM
    try:
        VCECEExplainer(VCECEConfig(variant="v_cece_repro", denoising_steps=20))
        raise AssertionError("Expected VCECEError for non-paper diffusion steps in v_cece_repro")
    except Exception as exc:
        assert "v_cece_repro" in str(exc)

    # 2. vlm_select_local_step retries on malformed output and accepts structured JSON
    attempts = []

    def flaky_vlm(prompt: str, image: Image.Image) -> str:
        attempts.append(prompt)
        if len(attempts) == 1:
            return "not valid json or list at all"
        return '{"action": "replace", "primary": "cat", "secondary": "dog"}'

    def mock_editor(
        image: Image.Image,
        detection_prompt: str,
        positive_prompt: str,
        attribution_mask: Image.Image | None = None,
    ):
        edited = Image.fromarray(np.full(image.size[::-1] + (3,), 230, dtype=np.uint8), mode="RGB")
        return edited, Image.new("L", image.size, 255)

    res = VCECEExplainer(
        config=VCECEConfig(
            variant="v_cece_repro",
            ordering="local",
            distance_metric="cece_msq",
            vlm_max_retries=2,
        ),
        editor=mock_editor,
        vlm_fn=flaky_vlm,
    ).explain(
        model,
        tensor,
        target_label="Dog",
        class_labels=["Cat", "Dog"],
        original_image=dark_img,
        source_concepts=["cat"],
        reference_dataset=[{"image_id": "d1", "concepts": ["dog"], "label": "Dog"}],
    )
    assert "error" not in res, res
    assert len(attempts) == 2
    assert res["counterfactual_status"] == "candidates_found"
    assert res["distance_metric"] == "cece_msq"


def test_default_v_cece_vlm_variant_filters_wordnet_and_retries():
    assert VCECEConfig().variant == "v_cece_vlm"

    model = _MeanBrightnessClassifier()
    dark_img = Image.fromarray(np.full((16, 16, 3), 20, dtype=np.uint8), mode="RGB")
    tensor = torch.full((1, 3, 16, 16), 20.0 / 255.0, dtype=torch.float32)

    calls: list[str] = []

    def vlm_fn(prompt: str, image: Image.Image) -> str:
        calls.append(prompt)
        if "source_concepts" in prompt:
            if len(calls) == 1:
                # First try returns only unresolvable non-WordNet gibberish -> triggers retry
                return '{"source_concepts": ["zzznonword1"], "target_concepts": ["zzznonword2"]}'
            # Second try returns valid WordNet nouns plus one non-WordNet term that gets filtered
            return (
                '{"source_concepts": ["cat", "whiskers", "zzznonword1"], '
                '"target_concepts": ["dog", "collar"]}'
            )
        return "natural background"

    def mock_editor(
        image: Image.Image,
        detection_prompt: str,
        positive_prompt: str,
        attribution_mask: Image.Image | None = None,
    ):
        edited = Image.fromarray(np.full(image.size[::-1] + (3,), 230, dtype=np.uint8), mode="RGB")
        return edited, Image.new("L", image.size, 255)

    res = VCECEExplainer(
        config=VCECEConfig(),  # defaults to v_cece_vlm
        editor=mock_editor,
        vlm_fn=vlm_fn,
    ).explain(
        model,
        tensor,
        target_label="Dog",
        class_labels=["Cat", "Dog"],
        original_image=dark_img,
    )
    assert "error" not in res, res
    assert res["method"] == "v_cece_vlm"
    assert res["conceptual_edits"]["concept_extraction_source"] == "vlm"
    assert res["conceptual_edits"]["source_concepts"] == ["cat", "whiskers"]
    assert res["conceptual_edits"]["target_concepts"] == ["dog", "collar"]
    assert res["counterfactual_status"] == "candidates_found"


# ---------------------------------------------------------------------------
# Regression tests for error handling, grounding honesty and mask alignment
# ---------------------------------------------------------------------------


def _bright_editor(calls: list | None = None):
    def editor(image, detection_prompt, positive_prompt, attribution_mask=None):
        if calls is not None:
            calls.append(attribution_mask)
        edited = Image.fromarray(np.full(image.size[::-1] + (3,), 230, dtype=np.uint8), mode="RGB")
        return edited, Image.new("L", image.size, 255)

    return editor


def _dark_inputs(size: int = 16):
    dark_img = Image.fromarray(np.full((size, size, 3), 20, dtype=np.uint8), mode="RGB")
    tensor = torch.full((1, 3, size, size), 20.0 / 255.0, dtype=torch.float32)
    return dark_img, tensor


def test_local_ordering_rejects_add_when_no_additions_remain():
    """A VLM 'add' with no addition candidates is retried, not popped from an empty list."""
    dark_img, tensor = _dark_inputs()
    replies = iter(
        [
            '{"action": "add", "primary": "frisbee", "secondary": "grass"}',
            '{"action": "remove", "primary": "ball", "secondary": "grass"}',
        ]
    )

    res = VCECEExplainer(
        config=VCECEConfig(variant="v_cece", ordering="local"),
        editor=_bright_editor(),
        vlm_fn=lambda prompt, image: next(replies),
    ).explain(
        _MeanBrightnessClassifier(),
        tensor,
        target_label="Dog",
        class_labels=["Cat", "Dog"],
        original_image=dark_img,
        source_concepts=["dog", "ball"],
        target_concepts=["dog"],
    )

    assert "error" not in res, res
    assert res["counterfactual_status"] == "candidates_found"
    assert res["edit_steps"][0]["action"] == "remove"


def test_local_ordering_returns_error_when_vlm_keeps_choosing_impossible_add():
    dark_img, tensor = _dark_inputs()
    res = VCECEExplainer(
        config=VCECEConfig(variant="v_cece", ordering="local", vlm_max_retries=1),
        editor=_bright_editor(),
        vlm_fn=lambda prompt, image: '{"action": "add", "primary": "frisbee", "secondary": "x"}',
    ).explain(
        _MeanBrightnessClassifier(),
        tensor,
        target_label="Dog",
        class_labels=["Cat", "Dog"],
        original_image=dark_img,
        source_concepts=["dog", "ball"],
        target_concepts=["dog"],
    )

    assert res["counterfactual_status"] == "editor_error"
    assert "no candidate objects to add" in res["error"]


def test_unresolvable_reference_concept_returns_concept_error():
    dark_img, tensor = _dark_inputs()
    res = VCECEExplainer(config=VCECEConfig(variant="v_cece"), editor=_bright_editor()).explain(
        _MeanBrightnessClassifier(),
        tensor,
        target_label="Dog",
        class_labels=["Cat", "Dog"],
        original_image=dark_img,
        source_concepts=["cat"],
        target_concepts=["dog"],
        reference_dataset=[
            {"image_id": "c1", "concepts": ["qwzxvnonword"], "label": "Cat"},
            {"image_id": "d1", "concepts": ["dog"], "label": "Dog"},
        ],
    )

    assert res["counterfactual_status"] == "concept_error"
    assert "Global concept importance failed" in res["error"]


def test_malformed_reference_file_returns_concept_error(tmp_path):
    bad = tmp_path / "refs.json"
    bad.write_text("{not json", encoding="utf-8")
    dark_img, tensor = _dark_inputs()
    res = VCECEExplainer(
        config=VCECEConfig(variant="v_cece", reference_dataset_path=str(bad)),
        editor=_bright_editor(),
    ).explain(
        _MeanBrightnessClassifier(),
        tensor,
        target_label="Dog",
        class_labels=["Cat", "Dog"],
        original_image=dark_img,
        source_concepts=["cat"],
        target_concepts=["dog"],
    )

    assert res["counterfactual_status"] == "concept_error"
    assert "reference dataset" in res["error"]


def test_global_ordering_without_reference_data_explains_the_cause():
    dark_img, tensor = _dark_inputs()
    res = VCECEExplainer(
        config=VCECEConfig(variant="v_cece", ordering="global"), editor=_bright_editor()
    ).explain(
        _MeanBrightnessClassifier(),
        tensor,
        target_label="Dog",
        class_labels=["Cat", "Dog"],
        original_image=dark_img,
        source_concepts=["cat"],
        target_concepts=["dog"],
    )

    assert res["counterfactual_status"] == "concept_error"
    assert "reference dataset" in res["error"]
    assert res["edit_steps"] == []


def test_unknown_ordering_is_rejected_and_ordering_is_normalized():
    with pytest.raises(VCECEError, match="ordering"):
        VCECEExplainer(VCECEConfig(ordering="sideways"))
    assert VCECEExplainer(VCECEConfig(ordering=" Local ")).config.ordering == "local"


def test_match_detected_concepts_uses_whole_words():
    assert match_detected_concepts(["cat", "dog"], ["catamaran"]) == []
    assert match_detected_concepts(["cat", "dog"], ["cats", "a dog"]) == ["cat", "dog"]
    assert match_detected_concepts(["cat"], []) == []


class _GroundingEditor:
    def __init__(self, detect):
        self._detect = detect

    def detect_visible_concepts(self, image, candidates):
        return self._detect(image, candidates)

    def edit(self, image, detection_prompt, positive_prompt, attribution_mask=None):
        return _bright_editor()(image, detection_prompt, positive_prompt, attribution_mask)


def _text_only_vlm(prompt: str, image: Image.Image) -> str:
    if "source_concepts" in prompt:
        return '{"source_concepts": ["cat", "whiskers"], "target_concepts": ["dog", "collar"]}'
    return "natural background"


@pytest.mark.parametrize(
    ("detect", "note_fragment"),
    [
        (lambda image, candidates: [], "detected none"),
        (lambda image, candidates: (_ for _ in ()).throw(RuntimeError("no weights")), "failed"),
    ],
)
def test_failed_grounding_is_reported_as_unverified(monkeypatch, detect, note_fragment):
    import src.agent.thread_context as thread_context

    monkeypatch.setattr(thread_context, "is_known_text_only_model", lambda *a, **k: True)
    monkeypatch.setattr(VCECEExplainer, "_effective_vlm_fn", lambda self: _text_only_vlm)
    dark_img, tensor = _dark_inputs()

    res = VCECEExplainer(VCECEConfig(), editor=_GroundingEditor(detect)).explain(
        _MeanBrightnessClassifier(),
        tensor,
        target_label="Dog",
        class_labels=["Cat", "Dog"],
        original_image=dark_img,
    )

    plan = res["conceptual_edits"]
    assert plan["visually_grounded"] is False
    assert plan["concept_extraction_source"] == "vlm"
    assert note_fragment in plan["grounding_note"]
    assert plan["source_concepts"] == ["cat", "whiskers"]


def test_successful_grounding_keeps_only_detected_concepts(monkeypatch):
    import src.agent.thread_context as thread_context

    monkeypatch.setattr(thread_context, "is_known_text_only_model", lambda *a, **k: True)
    monkeypatch.setattr(VCECEExplainer, "_effective_vlm_fn", lambda self: _text_only_vlm)
    dark_img, tensor = _dark_inputs()
    editor = _GroundingEditor(lambda image, candidates: ["cat"])

    res = VCECEExplainer(VCECEConfig(), editor=editor).explain(
        _MeanBrightnessClassifier(),
        tensor,
        target_label="Dog",
        class_labels=["Cat", "Dog"],
        original_image=dark_img,
    )

    plan = res["conceptual_edits"]
    assert plan["visually_grounded"] is True
    assert plan["concept_extraction_source"] == "llm_grounding_dino"
    assert plan["source_concepts"] == ["cat"]
    assert "grounding_note" not in plan


def test_vlm_context_fallback_is_reported(monkeypatch):
    def failing_context_vlm(prompt: str, image: Image.Image) -> str:
        raise RuntimeError("endpoint down")

    monkeypatch.setattr(VCECEExplainer, "_effective_vlm_fn", lambda self: failing_context_vlm)
    dark_img, tensor = _dark_inputs()

    res = VCECEExplainer(
        VCECEConfig(variant="v_cece_vlm", ordering="global_local"), editor=_bright_editor()
    ).explain(
        _MeanBrightnessClassifier(),
        tensor,
        target_label="Dog",
        class_labels=["Cat", "Dog"],
        original_image=dark_img,
        source_concepts=["cat", "ball"],
        target_concepts=["cat"],
    )

    assert res["counterfactual_status"] == "candidates_found", res
    assert res["edit_steps"][0]["vlm_context_fallback"] is True
    assert "default edit prompt" in res["warnings"][0]


def test_attribution_mask_drops_letterbox_padding(monkeypatch):
    """A non-square image's GEFA mask must map the content area, not the padded square."""
    from src.models.instance_store import prepare_pil_image_with_info
    from src.xai.image import ImageExplainer

    preprocessing = {"size": [16, 16], "color_mode": "rgb", "resize_mode": "letterbox"}
    wide = Image.fromarray(np.full((16, 48, 3), 20, dtype=np.uint8), mode="RGB")
    tensor, info = prepare_pil_image_with_info(wide, preprocessing=preprocessing)
    info = info.to_dict()
    top, left = info["padding"]["top"], info["padding"]["left"]
    height = info["resized_content_size"]["height"]
    width = info["resized_content_size"]["width"]
    assert top > 0  # the 48x16 image really is letterboxed into 16x16

    def fake_gefa(self, model, t_in, **kwargs):
        heatmap = np.zeros((16, 16), dtype=np.float32)
        heatmap[top : top + height, left : left + width // 2] = 1.0  # left half of content
        return {"heatmap": heatmap}

    monkeypatch.setattr(ImageExplainer, "_compute_gefa_heatmap", fake_gefa)
    masks: list = []

    res = VCECEExplainer(
        VCECEConfig(variant="v_cece_attribution", ordering="global_local"),
        editor=_bright_editor(masks),
        vlm_fn=lambda prompt, image: "natural background",
    ).explain(
        _MeanBrightnessClassifier(),
        tensor,
        target_label="Dog",
        class_labels=["Cat", "Dog"],
        original_image=wide,
        preprocessing=preprocessing,
        source_concepts=["cat"],
        target_concepts=["dog"],
    )

    assert "error" not in res, res
    mask = np.asarray(masks[0], dtype=np.float32)
    assert mask.shape == (16, 48)
    # The whole height of the left half is masked (old code masked only the middle rows).
    assert mask[0, :20].mean() > 200
    assert mask[15, :20].mean() > 200
    assert mask[:, 28:].mean() < 30
