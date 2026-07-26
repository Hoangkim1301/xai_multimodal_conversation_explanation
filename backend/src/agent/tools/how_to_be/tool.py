"""explain_how_to_be_that tool — counterfactual suggestions."""

from langchain_core.tools import tool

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


def _how_to_be_text(record, instance: dict, target_label: str) -> dict:
    """Suggest token-level edits that can move text toward a target label."""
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
        probabilities = predict_fn([text])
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

    feature_changes = {}

    for item in opposing_tokens[:3]:
        token = item["token"]
        feature_changes[token] = {
            "original": 1.0,
            "counterfactual": 0.0,
            "difference": -1.0,
        }

    counterfactuals = []
    if feature_changes:
        counterfactuals.append(
            {
                "predicted_label": target_label,
                "feature_changes": feature_changes,
            }
        )

    return {
        "modality": "text",
        "method": "text_lime_counterfactual",
        "original_prediction": current_label,
        "target_label": target_label,
        "counterfactuals": counterfactuals,
        "supporting_tokens": supporting_tokens[:5],
        "opposing_tokens": opposing_tokens[:5],
        "highlighted_text": explanation.get("highlighted_text"),
        "warning": (
            "Text counterfactuals are heuristic token-level edit suggestions. "
            "They highlight phrases to soften or keep, rather than guaranteed "
            "minimal edits."
        ),
    }


__all__ = ["explain_how_to_be_that"]
