"""explain_how_to_still_be_this tool — stability search."""

from langchain_core.tools import tool

from src.agent.model_context import resolve_model
from src.models import loader, metadata as meta_module
from src.xai.counterfactual import CounterfactualExplainer
from src.xai.text import TextExplainer


@tool
def explain_how_to_still_be_this(instance: dict, model_id: str | None = None) -> dict:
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


def _how_to_still_text(record, instance: dict) -> dict:
    """Estimate which tokens can change safely while preserving prediction."""
    text = instance.get("text") if isinstance(
        instance, dict) else str(instance)
    if not text or not text.strip():
        return {"error": "Please provide text to classify in instance['text']."}

    explainer = TextExplainer()
    predict_fn = explainer._build_predict_fn(record.model)
    if predict_fn is None:
        return {"error": "Text stability analysis is not supported for this model type."}

    try:
        probabilities = predict_fn([text])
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

    for item in sorted(token_weights, key=lambda entry: entry["weight"]):
        token = item["token"]
        normalized = item["weight"] / max_weight
        if normalized <= 0.35:
            stable_features.append(
                {
                    "feature": token,
                    "original_value": "lower influence token",
                    "tolerance": 1.0,
                    "weight": round(item["signed_weight"], 4),
                }
            )

    for item in sorted(token_weights, key=lambda entry: entry["weight"], reverse=True):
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

    return {
        "modality": "text",
        "method": "text_lime_stability",
        "current_prediction": current_label,
        "stable_features": stable_features[:5],
        "sensitive_features": sensitive_features[:5],
        "warning": (
            "Text stability is estimated from token importance. Low-influence "
            "tokens are safer to edit, while high-influence tokens are more "
            "likely to change the label if rewritten."
        ),
    }


__all__ = ["explain_how_to_still_be_this"]
