"""explain_how_to_be_that tool — counterfactual suggestions."""

import json
import string

import numpy as np
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool

from src.agent.llm_factory import create_llm
from src.agent.message_utils import message_content_to_text
from src.agent.model_context import resolve_model
from src.models import metadata as meta_module
from src.xai.counterfactual import CounterfactualExplainer


def _normalize_word(word: str) -> str:
    """Normalize a generated token for the text stability tool."""
    return word.strip(string.punctuation).lower()


def _extract_target_vocabulary(
    model, target_index: int, limit: int = 30, strongest: bool = True
) -> list[dict]:
    """Return high-weight unigram features for a linear text classifier."""
    steps = getattr(model, "steps", [])
    vectorizer = next(
        (step for _, step in steps if hasattr(step, "get_feature_names_out")), None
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
    raw = coefficient_model.coef_
    coefficients = np.asarray(
        raw.toarray() if hasattr(raw, "toarray") else raw)
    if coefficients.shape[0] == 1 and len(classes) == 2:
        weights = coefficients[0] if target_index == 1 else -coefficients[0]
    elif target_index < coefficients.shape[0]:
        weights = coefficients[target_index]
    else:
        return []

    positive = np.flatnonzero(weights > 0)
    ordered = positive[np.argsort(weights[positive])]
    if strongest:
        ordered = ordered[::-1]
    result = []
    for index in ordered:
        word = str(features[index])
        if " " in word or not word.isalpha() or len(word) < 2:
            continue
        result.append(
            {"word": word, "weight": round(float(weights[index]), 4)})
        if len(result) >= limit:
            break
    return result


def _ask_llm(system_prompt: str, payload: dict) -> dict:
    """Compatibility helper used by the separate text stability tool."""
    response = create_llm(temperature=0.2).invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=json.dumps(payload)),
        ],
        config={"callbacks": [], "tags": ["internal_counterfactual_llm"]},
    )
    text = message_content_to_text(response.content).strip()
    if text.startswith("```"):
        text = "\n".join(text.splitlines()[1:-1]).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("LLM did not return a JSON object.")
    result = json.loads(text[start: end + 1])
    if not isinstance(result, dict):
        raise ValueError("LLM response must be a JSON object.")
    return result


@tool
def explain_how_to_be_that(
    instance: dict, target_label: str, model_id: str | None = None
) -> dict:
    """Suggest verified changes that make the model predict a target label.

    Text uses LIME-guided Polyjuice generation with exact named-entity
    preservation. Tabular data uses DiCE when training data is available and
    the existing synthetic perturbation fallback otherwise.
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
        [feature.name for feature in model_meta.dataset.feature_specs]
        if model_meta and model_meta.dataset.feature_specs
        else list(instance.keys())
    )

    training_data = None
    if record.training_data_path:
        import pandas as pd

        try:
            frame = pd.read_csv(record.training_data_path)
            training_data = (
                frame[feature_names].values if feature_names else frame.values
            )
        except Exception:
            training_data = None

    return CounterfactualExplainer().explain(
        record.model,
        instance,
        target_class=target_label,
        training_data=training_data,
        feature_names=feature_names,
    )


def _how_to_be_text(record, instance: dict, target_label: str) -> dict:
    """Generate LIME-guided, entity-preserving Polyjuice counterfactuals."""
    from src.config.settings import settings
    from src.xai.text_counterfactual import (
        PolyjuiceConfig,
        TextCounterfactualExplainer,
    )

    text = instance.get("text") if isinstance(
        instance, dict) else str(instance)
    config = PolyjuiceConfig(
        model_path=settings.polyjuice_model_path,
        device=settings.polyjuice_device,
        local_files_only=settings.polyjuice_local_files_only,
    )
    return TextCounterfactualExplainer(
        config=config,
        ner_model=settings.text_ner_model,
    ).explain(record.model, text, target_label, record.classes)


__all__ = ["explain_how_to_be_that"]
