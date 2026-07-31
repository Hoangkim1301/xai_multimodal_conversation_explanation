"""explain_how_to_be_that tool — counterfactual suggestions."""

import json
import string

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


def _extract_target_vocabulary(model, target_index: int, limit: int = 30) -> list[dict]:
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

    vocabulary = []
    for index in np.argsort(weights)[::-1]:
        word = str(features[index])
        weight = float(weights[index])
        if weight <= 0 or " " in word or not word.isalpha() or len(word) < 2:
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
        ]
    )
    return _parse_llm_json(response.content)


def _how_to_be_text(record, instance: dict, target_label: str) -> dict:
    """Generate and verify fixed-word-count replacements for a target label."""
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

    target_vocabulary = _extract_target_vocabulary(record.model, target_index)
    if not target_vocabulary:
        return {
            "error": (
                "This text model does not expose weighted vocabulary features "
                "for the requested target label."
            )
        }

    editable_positions = _editable_positions(text, opposing_tokens)
    if not editable_positions:
        return {
            "error": "LIME did not identify replaceable words opposing the target label."
        }

    try:
        generated = _ask_llm(
            (
                "Generate exactly five readable candidate texts. Keep the same "
                "number of whitespace-separated words as the original. Change "
                "one to three words, only at editable positions, and use "
                "replacement words only from target_vocabulary. Return JSON as "
                "{\"candidates\": [{\"text\": \"...\"}]}. Do not claim "
                "predictions."
            ),
            {
                "original_text": text,
                "target_label": target_label,
                "editable_positions": editable_positions,
                "target_vocabulary": target_vocabulary,
            },
        )
    except Exception as exc:
        return {"error": f"Text candidate generation failed: {exc}"}

    original_words = text.split()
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
        if len(candidate_words) != len(original_words):
            continue

        changed_positions = [
            index
            for index, (original, replacement) in enumerate(
                zip(original_words, candidate_words)
            )
            if original != replacement
        ]
        if not changed_positions or len(changed_positions) > 3:
            continue
        if not set(changed_positions).issubset(allowed_positions):
            continue
        if any(
            _normalize_word(candidate_words[index]) not in allowed_vocabulary
            for index in changed_positions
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
                "changed_token_count": len(changed_positions),
                "word_count_preserved": True,
                "replacements": [
                    {
                        "position": index,
                        "original": original_words[index],
                        "replacement": candidate_words[index],
                    }
                    for index in changed_positions
                ],
            }
        )
        seen.add(candidate_text)

    if verified:
        try:
            review = _ask_llm(
                (
                    "Check whether each candidate is readable, understandable, "
                    "and not gibberish. Do not rewrite it and do not judge its "
                    "classification. Return JSON as "
                    "{\"accepted_candidate_ids\": [0, 1]}."
                ),
                {
                    "candidates": [
                        {"candidate_id": item["candidate_id"], "text": item["text"]}
                        for item in verified
                    ]
                },
            )
            accepted_ids = {
                int(candidate_id)
                for candidate_id in review.get("accepted_candidate_ids", [])
            }
            verified = [
                item for item in verified if item["candidate_id"] in accepted_ids
            ]
        except Exception as exc:
            return {"error": f"Text candidate readability check failed: {exc}"}

    verified.sort(
        key=lambda item: (item["changed_token_count"], -item["target_probability"])
    )
    counterfactuals = verified[:3]
    for item in counterfactuals:
        item.pop("candidate_id", None)

    return {
        "modality": "text",
        "method": "verified_text_counterfactual",
        "original_text": text,
        "original_prediction": current_label,
        "target_label": target_label,
        "counterfactuals": counterfactuals,
        "editable_positions": editable_positions,
        "target_vocabulary": target_vocabulary[:10],
        "supporting_tokens": supporting_tokens[:5],
        "opposing_tokens": opposing_tokens[:5],
        "highlighted_text": explanation.get("highlighted_text"),
        "warning": (
            "Returned candidates preserve word count, pass an LLM readability "
            "check, and are verified by the uploaded classifier."
        ),
    }


__all__ = ["explain_how_to_be_that"]
