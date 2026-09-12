import os

import pytest

from src.xai.text_counterfactual import (
    Entity,
    PolyjuiceConfig,
    PolyjuiceGenerator,
    SpacyEntityRecognizer,
    _lime_guided_prompts,
    changes_protected_entity_token,
    decode_polyjuice_blanks,
    preserves_entities,
)


class CountryRecognizer:
    def recognize(self, text):
        entities = []
        for country in ("India", "Iran"):
            start = text.find(country)
            if start >= 0:
                entities.append(Entity(country, "GPE", start, start + len(country)))
        return entities


def test_lime_prompts_never_mask_named_entity():
    text = "India played badly today"
    entities = [Entity("India", "GPE", 0, 5)]
    weights = [
        {"token": "India", "weight": -0.9},
        {"token": "badly", "weight": -0.7},
    ]

    prompts, editable = _lime_guided_prompts(text, weights, entities)

    assert prompts == ["India played [BLANK] today"]
    assert [item["word"] for item in editable] == ["badly"]


def test_polyjuice_answer_spans_are_reconstructed_as_complete_text():
    assert decode_polyjuice_blanks(
        "india [BLANK] worldcup.", "wins the [ANSWER]"
    ) == "india wins the worldcup."
    assert decode_polyjuice_blanks(
        "india [BLANK] [BLANK]", "EMPTY [ANSWER] tournament [ANSWER]"
    ) == "india tournament"


def test_lime_prompts_include_cumulative_multiword_mask():
    text = "India played very badly"
    entities = [Entity("India", "GPE", 0, 5)]
    weights = [
        {"token": "badly", "weight": -0.9},
        {"token": "played", "weight": -0.7},
    ]

    prompts, _ = _lime_guided_prompts(text, weights, entities)

    assert "India [BLANK] very [BLANK]" in prompts


def test_entity_preservation_rejects_replacement_with_same_entity_type():
    recognizer = CountryRecognizer()
    original = recognizer.recognize("India played badly today")

    preserved, candidate_entities = preserves_entities(
        original, "Iran played well today", recognizer
    )

    assert preserved is False
    assert candidate_entities[0].label == "GPE"


def test_entity_preservation_accepts_exact_entity():
    recognizer = CountryRecognizer()
    original = recognizer.recognize("India played badly today")

    preserved, candidate_entities = preserves_entities(
        original, "India played well today", recognizer
    )

    assert preserved is True
    assert candidate_entities == original


def test_entity_preservation_allows_capitalization_only():
    recognizer = CountryRecognizer()
    original = [Entity("india", "GPE", 0, 5)]

    preserved, _ = preserves_entities(original, "India played well today", recognizer)

    assert preserved is True


def test_structural_guard_rejects_edit_to_entity_containing_token():
    entities = [Entity("india", "GPE", 0, 5)]

    assert changes_protected_entity_token(
        "india wins worldcup.", "india's no big leagues", entities
    )
    assert not changes_protected_entity_token(
        "india wins worldcup.", "india enters technology sector.", entities
    )


def test_installed_spacy_model_recognizes_country():
    spacy = pytest.importorskip("spacy")
    if not spacy.util.is_package("en_core_web_sm"):
        pytest.skip("en_core_web_sm is not installed")

    entities = SpacyEntityRecognizer("en_core_web_sm").recognize(
        "India played well today."
    )

    assert any(entity.text == "India" and entity.label == "GPE" for entity in entities)


@pytest.mark.skipif(
    os.getenv("RUN_POLYJUICE_SMOKE") != "1",
    reason="Set RUN_POLYJUICE_SMOKE=1 to load the real checkpoint.",
)
def test_official_polyjuice_checkpoint_generates_text():
    generator = PolyjuiceGenerator(
        PolyjuiceConfig(candidates_per_prompt=1, local_files_only=False)
    )

    candidates = generator.generate(
        "The movie was boring.", ["The movie was [BLANK]."]
    )

    assert candidates
    assert all("[BLANK]" not in candidate for candidate in candidates)
