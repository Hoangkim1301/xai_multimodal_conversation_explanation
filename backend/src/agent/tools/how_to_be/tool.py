"""explain_how_to_be_that tool — counterfactual suggestions."""

import json
import math
import string
from difflib import SequenceMatcher

import numpy as np
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool

from src.agent.llm_factory import create_llm
from src.agent.message_utils import message_content_to_text
from src.agent.model_context import resolve_model
from src.models import loader, metadata as meta_module
from src.xai.counterfactual import CounterfactualExplainer
from src.xai.text import TextExplainer


@tool
def explain_how_to_be_that(instance: dict, target_label: str, model_id: str | None = None) -> dict:
    """Suggest how the input could be changed to obtain a target label.

    Uses counterfactual generation (DiCE if training data available,
    synthetic perturbation fallback otherwise) to show what feature
    changes would make the model predict the target label.

    Args:
        instance: Feature name -> value dict.
            Example: {"glucose": 148, "bmi": 33.6, "age": 50}
        target_label: Desired predicted label.
            Example: "positive", "setosa", "virginica"

    Returns:
        Dict with keys: original_prediction, target_label,
        counterfactuals (list of feature change sets), method,
        data_source, warning.
    """
    record = resolve_model(model_id)
    if record is None:
        return {"error": "No model loaded. Please upload a .pkl classifier first."}

    if record.modality == "text":
        return _how_to_be_text(record, instance, target_label)
    if record.modality != "tabular":
        return {
            "error": (
                "Counterfactual generation is currently supported for tabular "
                "and text models."
            )
        }

    model_meta = meta_module.get(record.model_id)
    feature_names = (
        [f.name for f in model_meta.dataset.feature_specs]
        if model_meta and model_meta.dataset.feature_specs
        else list(instance.keys())
    )

    training_data = None
    if record.training_data_path:
        import pandas as pd
        try:
            df = pd.read_csv(record.training_data_path)
            training_data = df[feature_names].values if feature_names else df.values
        except Exception:
            training_data = None

    explainer = CounterfactualExplainer()
    return explainer.explain(
        record.model,
        instance,
        target_class=target_label,
        training_data=training_data,
        feature_names=feature_names,
    )


def _resolve_label_index(label: str, record) -> int | None:
    """Map a label string to the active model's class index."""
    classes = record.classes or []
    for index, value in enumerate(classes):
        if str(value) == str(label):
            return index
    try:
        return int(label)
    except (TypeError, ValueError):
        return None


def _label_for_index(index: int, record) -> str:
    classes = record.classes or []
    if 0 <= index < len(classes):
        return str(classes[index])
    return str(index)


def _extract_target_vocabulary(
    model,
    target_index: int,
    limit: int = 30,
    strongest: bool = True,
) -> list[dict]:
    """Return high-weight unigram features for a target class."""
    steps = getattr(model, "steps", [])
    vectorizer = next(
        (step for _, step in steps if hasattr(step, "get_feature_names_out")),
        None,
    )
    classifier = steps[-1][1] if steps else model
    coefficient_model = classifier if hasattr(classifier, "coef_") else None
    if coefficient_model is None:
        for calibrated in getattr(classifier, "calibrated_classifiers_", []):
            candidate = getattr(calibrated, "estimator", None) or getattr(
                calibrated, "base_estimator", None
            )
            if hasattr(candidate, "coef_"):
                coefficient_model = candidate
                break

    if vectorizer is None or coefficient_model is None:
        return []

    classifier_classes = getattr(classifier, "classes_", None)
    classes = list(
        classifier_classes
        if classifier_classes is not None
        else getattr(coefficient_model, "classes_", [])
    )
    if not 0 <= target_index < len(classes):
        return []

    features = np.asarray(vectorizer.get_feature_names_out())
    raw_coefficients = coefficient_model.coef_
    coefficients = np.asarray(
        raw_coefficients.toarray()
        if hasattr(raw_coefficients, "toarray")
        else raw_coefficients,
        dtype=float,
    )
    if coefficients.shape[0] == 1 and len(classes) == 2:
        weights = coefficients[0] if target_index == 1 else -coefficients[0]
    elif target_index < coefficients.shape[0]:
        weights = coefficients[target_index]
    else:
        return []

    positive_indices = np.flatnonzero(weights > 0)
    ordered_indices = positive_indices[np.argsort(weights[positive_indices])]
    if strongest:
        ordered_indices = ordered_indices[::-1]

    vocabulary = []
    for index in ordered_indices:
        word = str(features[index])
        weight = float(weights[index])
        if " " in word or not word.isalpha() or len(word) < 2:
            continue
        vocabulary.append({"word": word, "weight": round(weight, 4)})
        if len(vocabulary) >= limit:
            break
    return vocabulary


def _normalize_word(word: str) -> str:
    return word.strip(string.punctuation).lower()


def _editable_positions(text: str, opposing_tokens: list[dict]) -> list[dict]:
    """Map up to three negative LIME tokens back to word positions."""
    words = text.split()
    selected = []
    used_positions = set()
    for item in opposing_tokens:
        token = _normalize_word(str(item["token"]))
        for position, word in enumerate(words):
            if position in used_positions or _normalize_word(word) != token:
                continue
            selected.append(
                {
                    "position": position,
                    "word": word,
                    "weight": float(item["weight"]),
                }
            )
            used_positions.add(position)
            break
        if len(selected) == 3:
            break
    return selected


def _parse_llm_json(content) -> dict:
    text = message_content_to_text(content).strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1]).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("LLM did not return a JSON object.")
    payload = json.loads(text[start:end + 1])
    if not isinstance(payload, dict):
        raise ValueError("LLM response must be a JSON object.")
    return payload


def _ask_llm(system_prompt: str, payload: dict) -> dict:
    response = create_llm(temperature=0.2).invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=json.dumps(payload)),
        ],
        config={"callbacks": [], "tags": ["internal_counterfactual_llm"]},
    )
    return _parse_llm_json(response.content)


def _how_to_be_text(record, instance: dict, target_label: str) -> dict:
    """Generate and verify limited token edits for a target label."""
    text = instance.get("text") if isinstance(instance, dict) else str(instance)
    if not text or not text.strip():
        return {"error": "Please provide text to classify in instance['text']."}

    target_index = _resolve_label_index(target_label, record)
    if target_index is None:
        return {
            "error": f"Target label '{target_label}' not found in model classes: {record.classes}"
        }

    explainer = TextExplainer()
    predict_fn = explainer._build_predict_fn(record.model)
    if predict_fn is None:
        return {"error": "Text counterfactuals are not supported for this model type."}

    try:
        probabilities = np.asarray(predict_fn([text]), dtype=float)
        current_index = int(probabilities[0].argmax())
    except Exception as exc:
        return {"error": f"Text prediction failed: {exc}"}

    current_label = _label_for_index(current_index, record)
    if current_index == target_index:
        return {
            "modality": "text",
            "method": "text_lime_counterfactual",
            "original_prediction": current_label,
            "target_label": target_label,
            "counterfactuals": [],
            "note": "The text already matches the requested target label.",
        }

    explanation = explainer.explain(
        record.model,
        text,
        target_class=target_index,
        method="lime",
    )
    if "error" in explanation:
        return explanation

    token_weights = [
        {"token": str(token), "weight": float(weight)}
        for token, weight in zip(
            explanation.get("tokens", []),
            explanation.get("weights", []),
        )
    ]
    opposing_tokens = sorted(
        [item for item in token_weights if item["weight"] < 0],
        key=lambda item: item["weight"],
    )
    supporting_tokens = sorted(
        [item for item in token_weights if item["weight"] > 0],
        key=lambda item: item["weight"],
        reverse=True,
    )

    editable_positions = _editable_positions(text, opposing_tokens)
    if not editable_positions:
        return {
            "error": "LIME did not identify replaceable words opposing the target label."
        }

    target_vocabulary = _extract_target_vocabulary(record.model, target_index)
    vocabulary_source = "classifier_coefficients"
    if not target_vocabulary:
        try:
            suggested = _ask_llm(
                (
                    "Suggest up to twelve single-word replacement tokens that "
                    "are strongly associated with the requested target label. "
                    "Return lowercase words only as JSON: "
                    '{"words": ["word1", "word2"]}.'
                ),
                {
                    "original_text": text,
                    "target_label": target_label,
                    "editable_positions": editable_positions,
                },
            )
        except Exception as exc:
            return {"error": f"Target-word suggestion failed: {exc}"}

        seen_words = set()
        target_vocabulary = []
        for value in suggested.get("words", [])[:12]:
            word = _normalize_word(str(value))
            if not word.isalpha() or len(word) < 2 or word in seen_words:
                continue
            seen_words.add(word)
            target_vocabulary.append({"word": word})
        vocabulary_source = "llm_suggestion"

    if not target_vocabulary:
        return {"error": "No usable replacement words were found for the target label."}

    original_words = text.split()
    min_word_count = max(1, math.ceil(len(original_words) * 0.70))
    max_word_count = max(min_word_count, math.floor(len(original_words) * 1.30))

    try:
        generated = _ask_llm(
            (
                "Generate exactly five coherent candidate texts. You may add, "
                "remove, or replace words, but each complete sentence must have "
                "between min_word_count and max_word_count words. Rewrite as "
                "much as needed for a natural, logically coherent meaning. Each "
                "candidate must modify at least one editable word and naturally "
                "use at least one word from target_vocabulary. "
                "Return JSON as "
                "{\"candidates\": [{\"text\": \"...\"}]}. Do not claim "
                "predictions."
            ),
            {
                "original_text": text,
                "target_label": target_label,
                "editable_positions": editable_positions,
                "target_vocabulary": target_vocabulary,
                "min_word_count": min_word_count,
                "max_word_count": max_word_count,
            },
        )
    except Exception as exc:
        return {"error": f"Text candidate generation failed: {exc}"}

    allowed_positions = {item["position"] for item in editable_positions}
    allowed_vocabulary = {item["word"].lower() for item in target_vocabulary}
    original_target_probability = float(probabilities[0, target_index])
    verified = []
    seen = set()

    for candidate in generated.get("candidates", [])[:5]:
        candidate_text = candidate.get("text") if isinstance(candidate, dict) else None
        if not isinstance(candidate_text, str) or candidate_text in seen:
            continue
        candidate_words = candidate_text.split()
        if not min_word_count <= len(candidate_words) <= max_word_count:
            continue

        changes = []
        changed_original_positions = set()
        changed_candidate_words = []
        token_edit_count = 0
        for operation, i1, i2, j1, j2 in SequenceMatcher(
            None, original_words, candidate_words
        ).get_opcodes():
            if operation == "equal":
                continue
            token_edit_count += max(i2 - i1, j2 - j1)
            changed_original_positions.update(range(i1, i2))
            changed_candidate_words.extend(candidate_words[j1:j2])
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
        if not changed_original_positions.intersection(allowed_positions):
            continue
        if not any(
            _normalize_word(word) in allowed_vocabulary
            for word in changed_candidate_words
        ):
            continue

        try:
            candidate_probabilities = np.asarray(
                predict_fn([candidate_text]), dtype=float
            )
            predicted_index = int(candidate_probabilities[0].argmax())
        except Exception:
            continue
        if predicted_index != target_index:
            continue

        target_probability = float(candidate_probabilities[0, target_index])
        verified.append(
            {
                "candidate_id": len(verified),
                "text": candidate_text,
                "predicted_label": _label_for_index(predicted_index, record),
                "target_probability": round(target_probability, 4),
                "confidence_gain": round(
                    target_probability - original_target_probability, 4
                ),
                "changed_token_count": token_edit_count,
                "word_count_preserved": len(candidate_words) == len(original_words),
                "word_count_change": len(candidate_words) - len(original_words),
                "replacements": changes,
            }
        )
        seen.add(candidate_text)

    if verified:
        try:
            review = _ask_llm(
                (
                    "Strictly accept only candidates that are grammatical and "
                    "logically coherent as standalone statements. Reject keyword "
                    "stuffing and combinations where an entity, action, and topic "
                    "do not sensibly belong together. A sentence need not be "
                    "factually true, but it must have a clear plausible meaning. "
                    "When uncertain, reject it. Do not rewrite candidates or judge "
                    "their classification. Order accepted IDs from most natural "
                    "and coherent to least. Return JSON as "
                    "{\"accepted_candidate_ids\": [0, 1]}."
                ),
                {
                    "target_label": target_label,
                    "candidates": [
                        {"candidate_id": item["candidate_id"], "text": item["text"]}
                        for item in verified
                    ]
                },
            )
            accepted_ids = [
                int(candidate_id)
                for candidate_id in review.get("accepted_candidate_ids", [])
            ]
            coherence_rank = {
                candidate_id: rank for rank, candidate_id in enumerate(accepted_ids)
            }
            verified = [
                {
                    **item,
                    "coherence_rank": coherence_rank[item["candidate_id"]],
                }
                for item in verified
                if item["candidate_id"] in coherence_rank
            ]
        except Exception as exc:
            return {"error": f"Text candidate readability check failed: {exc}"}

    verified.sort(
        key=lambda item: (
            item.get("coherence_rank", 0),
            -item["target_probability"],
        )
    )
    counterfactuals = verified[:3]
    for item in counterfactuals:
        item.pop("candidate_id", None)
        item.pop("coherence_rank", None)

    return {
        "modality": "text",
        "method": "verified_text_counterfactual",
        "original_text": text,
        "original_prediction": current_label,
        "target_label": target_label,
        "counterfactuals": counterfactuals,
        "new_sentences": [item["text"] for item in counterfactuals],
        "editable_positions": editable_positions,
        "allowed_word_count_range": {
            "minimum": min_word_count,
            "maximum": max_word_count,
        },
        "target_vocabulary": target_vocabulary[:10],
        "target_vocabulary_source": vocabulary_source,
        "supporting_tokens": supporting_tokens[:5],
        "opposing_tokens": opposing_tokens[:5],
        "highlighted_text": explanation.get("highlighted_text"),
        "warning": (
            "Returned candidates stay within a 30% sentence-length range, pass a "
            "strict LLM coherence check, and are verified by the uploaded "
            "classifier. LLM-suggested "
            "replacement words are only used when classifier weights are unavailable."
        ),
    }


__all__ = ["explain_how_to_be_that"]
