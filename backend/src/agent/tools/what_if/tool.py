"""explain_what_if tool — input modification scenario analysis."""

from langchain_core.tools import tool

from src.models import loader, metadata as meta_module


@tool
def explain_what_if(instance: dict) -> dict:
    """Show how predictions change under input modifications.

    The instance dict should contain the *modified* feature values the
    user wants to test. The tool compares the modified prediction against
    the most recent prediction context.

    Args:
        instance: Feature name -> value dict with the hypothetical values.
            Example: {"glucose": 105, "bmi": 30.0, "age": 50}

    Returns:
        Dict with keys: prediction (modified), all_probabilities,
        sensitivity (per-feature comparison if prior instance available),
        model_id.
    """
    record = loader.get_active()
    if record is None:
        return {"error": "No model loaded. Please upload a .pkl classifier first."}

    if record.model_type != "classifier":
        return {
            "error": f"Loaded model is a '{record.model_type}', not a classifier."
        }

    if record.modality == "image":
        return _what_if_image(record, instance)
    if record.modality == "text":
        return _what_if_text(record, instance)

    return _what_if_tabular(record, instance)


def _what_if_image(record, instance: dict) -> dict:
    from src.models.instance_store import get_latest_instance_id, load_tensor
    instance_id = instance.get("instance_id") if isinstance(instance, dict) else None
    if not instance_id:
        instance_id = get_latest_instance_id()
    if not instance_id:
        return {"error": "Upload an image first, then provide instance_id."}
    tensor = load_tensor(instance_id, preprocessing=record.preprocessing)
    if tensor is None:
        return {"error": f"Instance '{instance_id}' not found."}
    try:
        import torch
        with torch.no_grad():
            output = record.model(tensor)
        pred_idx = int(torch.argmax(output, dim=1).item())
        label = record.classes[pred_idx] if record.classes else str(pred_idx)
        return {
            "prediction": label,
            "confidence": None,
            "all_probabilities": None,
            "input_features": instance,
            "model_id": record.model_id,
        }
    except Exception as exc:
        return {"error": f"What-if analysis failed: {exc}"}


def _what_if_text(record, instance: dict) -> dict:
    text = instance.get("text") if isinstance(instance, dict) else str(instance)
    if not text or not text.strip():
        return {"error": "Please provide text in instance['text']."}
    try:
        from src.xai.text import TextExplainer
        explainer = TextExplainer()
        predict_fn = explainer._build_predict_fn(record.model)
        if predict_fn is None:
            return {"error": "Text prediction not supported for this model type."}
        proba = predict_fn([text])
        pred_idx = int(proba[0].argmax())
        label = record.classes[pred_idx] if record.classes else str(pred_idx)
        confidence = float(proba[0][pred_idx]) if proba.shape[1] > 1 else None
        return {
            "prediction": label,
            "confidence": confidence,
            "all_probabilities": None,
            "input_features": instance,
            "model_id": record.model_id,
        }
    except Exception as exc:
        return {"error": f"What-if analysis failed: {exc}"}


def _what_if_tabular(record, instance: dict) -> dict:
    model_meta = meta_module.get(record.model_id)
    feature_names = (
        [f.name for f in model_meta.dataset.feature_specs]
        if model_meta and model_meta.dataset.feature_specs
        else list(instance.keys())
    )

    import pandas as pd

    try:
        df = pd.DataFrame([instance], columns=feature_names)
        raw_prediction = record.model.predict(df)[0]

        label = loader.prediction_label(record, raw_prediction)

        all_proba = None
        confidence = None
        if hasattr(record.model, "predict_proba"):
            proba = record.model.predict_proba(df)[0]
            idx = loader.prediction_class_index(record, raw_prediction)
            confidence = float(proba[idx])
            all_proba = {
                loader.probability_label(record, i): float(p)
                for i, p in enumerate(proba)
            }

        return {
            "prediction": label,
            "confidence": confidence,
            "all_probabilities": all_proba,
            "input_features": _normalize_display_features(instance),
            "model_id": record.model_id,
        }

    except Exception as exc:
        return {"error": f"What-if analysis failed: {exc}"}


def _normalize_display_features(instance: dict) -> dict:
    """Keep categorical values intact while normalizing numeric-looking text."""
    if not isinstance(instance, dict):
        return instance

    normalized = {}
    for key, value in instance.items():
        if isinstance(value, (int, float)):
            normalized[key] = value
            continue
        if isinstance(value, str):
            stripped = value.strip()
            if stripped == "":
                normalized[key] = value
                continue
            try:
                normalized[key] = float(stripped)
                continue
            except (TypeError, ValueError):
                normalized[key] = value
                continue
        normalized[key] = value

    return normalized


__all__ = ["explain_what_if"]
