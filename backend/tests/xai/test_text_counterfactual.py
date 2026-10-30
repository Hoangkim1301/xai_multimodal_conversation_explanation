import os

import pytest
from src.xai.text_counterfactual import (
    Entity,
    PolyjuiceConfig,
    PolyjuiceGenerator,
    SpacyEntityRecognizer,
    _edit_budget,
    _lime_guided_prompts,
    _preserves_counterfactual_entities,
    _replacement_guidance,
    _unprotected_prompt,
    changes_protected_entity_token,
    decode_polyjuice_blanks,
    preserves_entities,
    target_vocabulary,
)


class CountryRecognizer:
    def recognize(self, text):
        entities = []
        for country in ("India", "Iran"):
            start = text.find(country)
            if start >= 0:
                entities.append(Entity(country, "GPE", start, start + len(country)))
        return entities


def test_replacement_guidance_distinguishes_helpful_edit_from_complete_flip():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    source = "awful service terrible movie boring acting dreadful support"
    changed = "great service excellent movie wonderful acting helpful support"
    model = make_pipeline(TfidfVectorizer(), LogisticRegression()).fit(
        [source, changed], ["neg", "pos"]
    )

    class NoEntities:
        def recognize(self, text):
            return []

    suggestions = _replacement_guidance(
        source,
        [(changed, [])],
        [],
        NoEntities(),
        model.predict_proba,
        ["neg", "pos"],
        1,
        model.predict_proba([source])[0],
    )
    assert model.predict([changed])[0] == "pos"
    assert len(suggestions) == 4
    assert all(item["confidence_gain"] > 0 for item in suggestions)
    assert all(item["target_class_verified"] is False for item in suggestions)
    assert all(item["predicted_label"] == "neg" for item in suggestions)


def test_full_rewrite_masks_all_words_except_entity_tokens():
    text = "iran launches missile strike against usa"
    entities = [Entity("iran", "GPE", 0, 4), Entity("usa", "GPE", 37, 40)]
    assert _unprotected_prompt(text, entities) == "iran [BLANK] usa"
    assert _unprotected_prompt("awful movie", []) == "[BLANK]"


def test_short_input_budget_allows_retry_and_preserves_anchor():
    assert _edit_budget("norway wins semi final to reach finals", 6) == 4
    assert _edit_budget("norway wins", 6) == 1
    assert _edit_budget("norway", 6) == 0
    assert _edit_budget("one two three four five six seven eight nine ten eleven twelve", 6) == 6


def test_target_vocabulary_comes_from_classifier_evidence():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    model = make_pipeline(TfidfVectorizer(), LogisticRegression()).fit(
        [
            "computer software technology",
            "computer software internet",
            "football team goal",
            "football team match",
        ],
        ["tech", "tech", "sports", "sports"],
    )
    assert "computer" in target_vocabulary(model, 1, 0)
    assert "football" not in target_vocabulary(model, 1, 0)
    assert "football" in target_vocabulary(model, 0, 1)


def test_mask_keeps_source_sentence_punctuation():
    prompts, _ = _lime_guided_prompts(
        "The movie was awful.", [{"token": "awful", "weight": -1}], []
    )
    assert prompts == ["The movie was [BLANK]."]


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
    assert (
        decode_polyjuice_blanks("india [BLANK] worldcup.", "wins the [ANSWER]")
        == "india wins the worldcup."
    )
    assert (
        decode_polyjuice_blanks("india [BLANK] [BLANK]", "EMPTY [ANSWER] tournament [ANSWER]")
        == "india tournament"
    )


def test_polyjuice_decoder_rejects_truncated_or_extra_answer_spans():
    assert decode_polyjuice_blanks("[BLANK] [BLANK]", "good [ANSWER] movie") == ""
    assert decode_polyjuice_blanks("[BLANK]", "good [ANSWER] movie [ANSWER]") == ""


def test_counterfactual_entity_guard_allows_new_entities_and_type_drift():
    spacy = pytest.importorskip("spacy")
    if not spacy.util.is_package("en_core_web_sm"):
        pytest.skip("en_core_web_sm is not installed")
    recognizer = SpacyEntityRecognizer("en_core_web_sm")
    source = "India lost the match."
    # NER type changes cannot invalidate the unchanged source name.
    entities = [Entity("India", "ORG", 0, 5)]
    candidate = "India won on Monday."
    preserved, recognized = _preserves_counterfactual_entities(
        source, entities, candidate, recognizer
    )
    assert preserved
    assert any(entity.text == "Monday" for entity in recognized)
    assert not preserves_entities(entities, candidate, recognizer)[0]
    assert not _preserves_counterfactual_entities(
        source, entities, "Iran won on Monday.", recognizer
    )[0]
    assert not _preserves_counterfactual_entities(
        source, entities, "Indian players won.", recognizer
    )[0]
    repeated = [Entity("India", "GPE", 0, 5), Entity("India", "GPE", 12, 17)]
    assert not _preserves_counterfactual_entities(
        "India faced India", repeated, "India won", recognizer
    )[0]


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

    entities = SpacyEntityRecognizer("en_core_web_sm").recognize("India played well today.")

    assert any(entity.text == "India" and entity.label == "GPE" for entity in entities)


@pytest.mark.skipif(
    os.getenv("RUN_POLYJUICE_SMOKE") != "1",
    reason="Set RUN_POLYJUICE_SMOKE=1 to load the real checkpoint.",
)
def test_official_polyjuice_checkpoint_generates_text():
    generator = PolyjuiceGenerator(PolyjuiceConfig(candidates_per_prompt=1, local_files_only=False))

    candidates = generator.generate("The movie was boring.", ["The movie was [BLANK]."])

    assert candidates
    assert all("[BLANK]" not in candidate for candidate in candidates)
