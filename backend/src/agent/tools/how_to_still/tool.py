"""explain_how_to_still_be_this tool — stability search."""

import math
from difflib import SequenceMatcher

import numpy as np
from langchain_core.tools import tool

from src.agent.model_context import resolve_model
from src.agent.tools.how_to_be.tool import (
    _ask_llm,
    _extract_target_vocabulary,
    _normalize_word,
)
from src.models import loader, metadata as meta_module
from src.xai.counterfactual import CounterfactualExplainer
from src.xai.text import TextExplainer


@tool
def explain_how_to_still_be_this(instance: dict, model_id: str | None = None, expected_label: str | None = None
                                 ) -> dict:
    """Identify changes that would preserve the current prediction.

    Perturbs each feature independently to find which ones can vary
    without flipping the model's decision.

    Args:
        instance: Feature name -> value dict.
            Example: {"glucose": 148, "bmi": 33.6, "age": 50}

    Returns:
        Dict with keys: current_prediction, stable_features,
        sensitive_features.
    """
    record = resolve_model(model_id)
    if record is None:
        return {"error": "No model loaded. Please upload a .pkl classifier first."}
    if record.modality == "text":
        return _how_to_still_text(record, instance)
    if record.modality != "tabular":
        return {
            "error": (
                "Stability analysis is currently supported for tabular and "
                "text models."
            )
        }

    model_meta = meta_module.get(record.model_id)
    feature_names = (
        [f.name for f in model_meta.dataset.feature_specs]
        if model_meta and model_meta.dataset.feature_specs
        else list(instance.keys())
    )

    # Validate the requested class before running Anchor.
    if expected_label is not None:
        import pandas as pd

        try:
            instance_df = pd.DataFrame(
                [instance],
                columns=feature_names,
            )

            current_pred = record.model.predict(instance_df)[0]
            current_label = loader.prediction_label(
                record.model, current_pred
            )

            if str(current_label) != str(expected_label):
                return {
                    "current_prediction": current_label,
                    "expected_label": str(expected_label),
                    "method": "validation",
                    "error": (
                        f"The model currently predicts '{current_label}', "
                        f"not '{expected_label}'. "
                        "Cannot preserve a class that is not "
                        "the current prediction."
                    ),
                    "suggested_tool": "explain_how_to_be_that",
                }

        except Exception as exc:
            return {
                "error": f"Prediction validation failed: {exc}"
            }

    training_data = None

    training_data = None

    if record.training_data_path is not None:
        import pandas as pd

        try:
            df = pd.read_csv(record.training_data_path)
        except Exception as exc:
            return {
                "error": f"Failed to read training data CSV: {exc}"
            }

        missing_features = [
            name for name in feature_names
            if name not in df.columns
        ]

        if missing_features:
            return {
                "error": (
                    "Training data is missing model feature columns: "
                    + ", ".join(missing_features)
                )
            }

        # Keep only model input features and preserve DataFrame columns.
        training_data = df[feature_names]

    explainer = CounterfactualExplainer()

    return explainer.stability_search(
        record.model,
        instance,
        feature_names=feature_names,
        training_data=training_data,
    )


def _label_for_index(index: int, record) -> str:
    classes = record.classes or []
    if 0 <= index < len(classes):
        return str(classes[index])
    return str(index)


def _token_positions(text: str, tokens: list[dict], limit: int = 3) -> list[dict]:
    """Map LIME tokens back to unique whitespace-token positions."""
    words = text.split()
    positions = []
    used = set()
    for item in tokens:
        token = _normalize_word(str(item["token"]))
        for index, word in enumerate(words):
            if index in used or _normalize_word(word) != token:
                continue
            positions.append(
                {
                    "position": index,
                    "word": word,
                    "weight": round(float(item["signed_weight"]), 4),
                }
            )
            used.add(index)
            break
        if len(positions) == limit:
            break
    return positions


def _how_to_still_text(record, instance: dict) -> dict:
    """Generate verified stable and near-boundary text variations."""
    text = instance.get("text") if isinstance(
        instance, dict) else str(instance)
    if not text or not text.strip():
        return {"error": "Please provide text to classify in instance['text']."}

    explainer = TextExplainer()
    predict_fn = explainer._build_predict_fn(record.model)
    if predict_fn is None:
        return {"error": "Text stability analysis is not supported for this model type."}

    try:
        probabilities = np.asarray(predict_fn([text]), dtype=float)
        current_index = int(probabilities[0].argmax())
    except Exception as exc:
        return {"error": f"Text prediction failed: {exc}"}

    current_label = _label_for_index(current_index, record)
    explanation = explainer.explain(
        record.model,
        text,
        target_class=current_index,
        method="lime",
    )
    if "error" in explanation:
        return explanation

    token_weights = [
        {"token": str(token), "weight": abs(float(weight)),
         "signed_weight": float(weight)}
        for token, weight in zip(
            explanation.get("tokens", []),
            explanation.get("weights", []),
        )
    ]
    if not token_weights:
        return {
            "modality": "text",
            "method": "text_lime_stability",
            "current_prediction": current_label,
            "stable_features": [],
            "sensitive_features": [],
            "note": "No token-level stability signals were available for this text.",
        }

    max_weight = max(item["weight"] for item in token_weights) or 1.0
    stable_features = []
    sensitive_features = []
    flexible_tokens = []

    for item in sorted(token_weights, key=lambda entry: entry["weight"]):
        token = item["token"]
        normalized = item["weight"] / max_weight
        if normalized <= 0.35:
            flexible_tokens.append(item)
            stable_features.append(
                {
                    "feature": token,
                    "original_value": "lower influence token",
                    "tolerance": 1.0,
                    "weight": round(item["signed_weight"], 4),
                }
            )

    sensitive_tokens = sorted(
        [item for item in token_weights if item["signed_weight"] > 0],
        key=lambda entry: entry["weight"],
        reverse=True,
    )
    for item in sensitive_tokens:
        if item["signed_weight"] <= 0:
            continue
        sensitive_features.append(
            {
                "feature": item["token"],
                "original_value": "high influence token",
                "flip_rate": round(min(0.99, item["weight"] / max_weight), 4),
                "weight": round(item["signed_weight"], 4),
            }
        )

    if not flexible_tokens:
        flexible_tokens = sorted(
            token_weights, key=lambda entry: entry["weight"])[:2]

    flexible_positions = _token_positions(text, flexible_tokens)
    sensitive_positions = _token_positions(text, sensitive_tokens)
    if not flexible_positions or not sensitive_positions:
        return {
            "error": "LIME did not identify enough text stability signals to generate examples."
        }

    weak_vocabulary = _extract_target_vocabulary(
        record.model,
        current_index,
        limit=20,
        strongest=False,
    )
    vocabulary_source = "classifier_coefficients"
    if not weak_vocabulary:
        try:
            suggested = _ask_llm(
                (
                    "Suggest up to twelve single-word, semantically natural "
                    "replacements that are neutral or only weakly supportive of "
                    "the current class. Return lowercase words only as JSON: "
                    '{"words": ["word1", "word2"]}.'
                ),
                {
                    "original_text": text,
                    "current_label": current_label,
                    "sensitive_positions": sensitive_positions,
                },
            )
        except Exception as exc:
            return {"error": f"Weak replacement-word suggestion failed: {exc}"}

        seen_words = set()
        weak_vocabulary = []
        for value in suggested.get("words", [])[:12]:
            word = _normalize_word(str(value))
            if not word.isalpha() or len(word) < 2 or word in seen_words:
                continue
            seen_words.add(word)
            weak_vocabulary.append({"word": word})
        vocabulary_source = "llm_suggestion"

    if not weak_vocabulary:
        return {"error": "No usable weak replacement words were found."}

    original_words = text.split()
    min_word_count = max(1, math.ceil(len(original_words) * 0.70))
    max_word_count = max(min_word_count, math.floor(
        len(original_words) * 1.30))

    try:
        generated = _ask_llm(
            (
                "Generate exactly eight coherent variations of the original text: "
                "four with case 'stable' and four with case 'borderline'. Stable "
                "variations should preserve important class evidence while making "
                "a natural paraphrase. Borderline variations should weaken or "
                "replace at least one sensitive position; use weak_vocabulary as "
                "optional guidance, but never force an unnatural word. They "
                "should still plausibly retain the current class. Every sentence "
                "must contain between min_word_count and max_word_count words. Avoid "
                "keyword stuffing and preserve a natural standalone meaning. Return "
                "JSON as {\"candidates\": [{\"text\": \"...\", "
                "\"case\": \"stable\"}]}. Do not claim predictions."
            ),
            {
                "original_text": text,
                "current_label": current_label,
                "flexible_positions": flexible_positions,
                "sensitive_positions": sensitive_positions,
                "weak_vocabulary": weak_vocabulary,
                "min_word_count": min_word_count,
                "max_word_count": max_word_count,
            },
        )
    except Exception as exc:
        return {"error": f"Text stability candidate generation failed: {exc}"}

    sensitive_indices = {item["position"] for item in sensitive_positions}
    sensitive_words = {
        _normalize_word(original_words[index]) for index in sensitive_indices
    }
    original_probability = float(probabilities[0, current_index])
    original_runner_up = max(
        (float(value) for index, value in enumerate(
            probabilities[0]) if index != current_index),
        default=0.0,
    )
    original_margin = original_probability - original_runner_up
    verified = []
    seen_texts = set()

    for candidate in generated.get("candidates", [])[:8]:
        if not isinstance(candidate, dict):
            continue
        candidate_text = candidate.get("text")
        intended_case = str(candidate.get("case", "")).lower()
        if (
            not isinstance(candidate_text, str)
            or candidate_text in seen_texts
            or intended_case not in {"stable", "borderline"}
        ):
            continue

        candidate_words = candidate_text.split()
        if not min_word_count <= len(candidate_words) <= max_word_count:
            continue

        changes = []
        changed_original_positions = set()
        changed_token_count = 0
        for operation, i1, i2, j1, j2 in SequenceMatcher(
            None, original_words, candidate_words
        ).get_opcodes():
            if operation == "equal":
                continue
            changed_token_count += max(i2 - i1, j2 - j1)
            changed_original_positions.update(range(i1, i2))
            changes.append(
                {
                    "operation": operation,
                    "position": i1,
                    "original": " ".join(original_words[i1:i2]),
                    "replacement": " ".join(candidate_words[j1:j2]),
                }
            )

        if not changes:
            continue
        if intended_case == "stable" and not any(
            _normalize_word(word) in sensitive_words for word in candidate_words
        ):
            continue
        if intended_case == "borderline":
            if not changed_original_positions.intersection(sensitive_indices):
                continue

        try:
            candidate_probabilities = np.asarray(
                predict_fn([candidate_text]), dtype=float
            )
            predicted_index = int(candidate_probabilities[0].argmax())
        except Exception:
            continue
        if predicted_index != current_index:
            continue

        row = candidate_probabilities[0]
        runner_up_index = max(
            (index for index in range(len(row)) if index != current_index),
            key=lambda index: row[index],
            default=current_index,
        )
        current_probability = float(row[current_index])
        runner_up_probability = (
            float(row[runner_up_index]
                  ) if runner_up_index != current_index else 0.0
        )
        margin = current_probability - runner_up_probability
        verified.append(
            {
                "candidate_id": len(verified),
                "intended_case": intended_case,
                "text": candidate_text,
                "predicted_label": current_label,
                "current_class_probability": round(current_probability, 4),
                "runner_up_label": _label_for_index(runner_up_index, record),
                "runner_up_probability": round(runner_up_probability, 4),
                "prediction_margin": round(margin, 4),
                "confidence_change": round(
                    current_probability - original_probability, 4
                ),
                "changed_token_count": changed_token_count,
                "word_count_change": len(candidate_words) - len(original_words),
                "replacements": changes,
            }
        )
        seen_texts.add(candidate_text)

    if verified:
        try:
            review = _ask_llm(
                (
                    "Accept only grammatical, logically coherent standalone "
                    "sentences. Reject keyword stuffing, contradictions, and "
                    "unnatural entity-action-topic combinations. Do not rewrite "
                    "or judge classification. Order accepted IDs from most "
                    "coherent to least. Return JSON as "
                    '{"accepted_candidate_ids": [0, 1]}.'
                ),
                {
                    "current_label": current_label,
                    "candidates": [
                        {"candidate_id": item["candidate_id"],
                            "text": item["text"]}
                        for item in verified
                    ],
                },
            )
            accepted_ids = [
                int(value) for value in review.get("accepted_candidate_ids", [])
            ]
            coherence_rank = {
                candidate_id: rank for rank, candidate_id in enumerate(accepted_ids)
            }
            verified = [
                {**item,
                    "coherence_rank": coherence_rank[item["candidate_id"]]}
                for item in verified
                if item["candidate_id"] in coherence_rank
            ]
        except Exception as exc:
            return {"error": f"Text stability coherence check failed: {exc}"}

    stable_cases = [
        item
        for item in verified
        if item["intended_case"] == "stable" and item["prediction_margin"] >= 0.25
    ]
    borderline_cases = [
        item
        for item in verified
        if item["intended_case"] == "borderline"
        and item["prediction_margin"] <= 0.15
    ]
    stable_cases.sort(
        key=lambda item: (item["coherence_rank"], -item["prediction_margin"])
    )
    borderline_cases.sort(
        key=lambda item: (item["coherence_rank"], item["prediction_margin"])
    )
    stable_cases = stable_cases[:3]
    borderline_cases = borderline_cases[:3]
    closest_to_boundary_cases = []
    if not borderline_cases:
        closest_to_boundary_cases = sorted(
            (
                item
                for item in verified
                if item["intended_case"] == "borderline"
            ),
            key=lambda item: (item["prediction_margin"],
                              item["coherence_rank"]),
        )[:3]

    for item in [
        *stable_cases,
        *borderline_cases,
        *closest_to_boundary_cases,
    ]:
        item.pop("candidate_id", None)
        item.pop("coherence_rank", None)
        item.pop("intended_case", None)

    return {
        "modality": "text",
        "method": "verified_text_stability",
        "original_text": text,
        "current_prediction": current_label,
        "original_probability": round(original_probability, 4),
        "original_prediction_margin": round(original_margin, 4),
        "stable_cases": stable_cases,
        "borderline_cases": borderline_cases,
        "closest_to_boundary_cases": closest_to_boundary_cases,
        "stable_features": stable_features[:5],
        "sensitive_features": sensitive_features[:5],
        "flexible_positions": flexible_positions,
        "sensitive_positions": sensitive_positions,
        "weak_replacement_vocabulary": weak_vocabulary[:10],
        "weak_vocabulary_source": vocabulary_source,
        "allowed_word_count_range": {
            "minimum": min_word_count,
            "maximum": max_word_count,
        },
        "borderline_threshold": 0.15,
        "stable_threshold": 0.25,
        "borderline_note": (
            None
            if borderline_cases
            else (
                "No coherent same-label candidate reached margin <= 0.15. "
                "The closest cases are not true borderline cases."
            )
        ),
        "warning": (
            "Every returned sentence preserves the uploaded classifier's label. "
            "Stable cases have margin >= 0.25; borderline cases have margin <= 0.15."
        ),
    }


__all__ = ["explain_how_to_still_be_this"]
