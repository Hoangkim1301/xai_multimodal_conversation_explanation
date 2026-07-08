"""Get prediction tool implementation — modality-aware dispatch."""

import pandas as pd
from langchain_core.tools import tool

from src.models import loader, metadata as meta_module


_LABEL_COLUMNS = {"target", "label", "labels",
                  "class", "classes", "outcome", "y"}


@tool
def get_prediction(instance: dict) -> dict:
    """Return the model's prediction for one data instance.

    Use this tool when the user asks what the model predicts for a specific
    set of feature values, a text string, or an uploaded image.

    Args:
        instance: One of the following shapes:
          - Tabular: {"feature_name": value, ...}
          - Text: {"text": "string to classify"}
          - Image: {"instance_id": "uuid-from-upload"}

    Returns:
        A dict with keys: predicted_label, confidence, all_probabilities,
        model_id, modality.
    """
    record = loader.get_active()
    if record is None:
        return {"error": "No model loaded. Please upload a .pkl classifier first."}
    if record.modality == "image":
        if record.model_type != "classifier":
            return {
                "error": f"Image prediction currently supports classifiers only, got '{record.model_type}'."
            }
        return _predict_image(record, instance)

    if record.modality == "text":
        if record.model_type != "classifier":
            return {
                "error": f"Text prediction currently supports classifiers only, got '{record.model_type}'."
            }
        return _predict_text(record, instance)

    if record.modality == "tabular":
        if record.model_type == "classifier":
            return _predict_tabular(record, instance)

        if record.model_type == "regressor":
            return _predict_tabular_regression(record, instance)

        return {
            "error": f"Unsupported tabular model type: '{record.model_type}'."
        }

    return {
        "error": f"Unsupported model modality: '{record.modality}'."
    }


def _predict_image(record, instance: dict) -> dict:
    from src.models.instance_store import load_tensor

    instance_id = instance.get("instance_id") if isinstance(
        instance, dict) else None
    if not instance_id:
        return {"error": "Upload an image first via the upload button, then provide instance_id."}

    tensor = load_tensor(instance_id)
    if tensor is None:
        return {"error": f"Instance '{instance_id}' not found or is not an image."}

    try:
        import torch
        with torch.no_grad():
            output = record.model(tensor)
        pred_idx = int(torch.argmax(output, dim=1).item())
        label = record.classes[pred_idx] if record.classes else str(pred_idx)
        return {
            "predicted_label": label,
            "confidence": None,
            "all_probabilities": None,
            "model_id": record.model_id,
            "modality": "image",
        }
    except Exception as exc:
        return {"error": f"Image prediction failed: {exc}"}


def _predict_text(record, instance: dict) -> dict:
    text = instance.get("text") if isinstance(
        instance, dict) else str(instance)
    if not text or not text.strip():
        return {"error": "Please provide text to classify in instance['text']."}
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
            "predicted_label": label,
            "confidence": confidence,
            "all_probabilities": None,
            "model_id": record.model_id,
            "modality": "text",
        }
    except Exception as exc:
        return {"error": f"Text prediction failed: {exc}"}


def _predict_tabular(record, instance: dict) -> dict:
    instance = _normalize_tabular_instance(instance, record)

    model_meta = meta_module.get(record.model_id)
    if model_meta and model_meta.dataset.feature_specs:
        expected = {f.name for f in model_meta.dataset.feature_specs}
        provided = set(instance.keys())
        missing = expected - provided
        missing.discard("instance_id")
        if missing:
            return {"error": f"Missing required features: {sorted(missing)}"}

    try:
        df = pd.DataFrame([instance])
        raw_prediction = record.model.predict(df)[0]

        raw_label = str(raw_prediction)

        if record.classes:
            class_labels = [str(c) for c in record.classes]

            if raw_label in class_labels:
                label = raw_label
                predicted_index = class_labels.index(raw_label)
            else:
                try:
                    predicted_index = int(raw_prediction)
                    label = class_labels[predicted_index]
                except (ValueError, IndexError):
                    label = raw_label
                    predicted_index = None
        else:
            label = raw_label
            predicted_index = None
            class_labels = None

        all_proba = None
        confidence = None

        if hasattr(record.model, "predict_proba"):
            proba = record.model.predict_proba(df)[0]

            if record.classes:
                all_proba = {
                    class_labels[i]: float(p)
                    for i, p in enumerate(proba)
                }

                if predicted_index is not None:
                    confidence = float(proba[predicted_index])
                elif label in class_labels:
                    confidence = float(proba[class_labels.index(label)])
                else:
                    confidence = float(max(proba))
            else:
                predicted_index = int(proba.argmax())
                confidence = float(proba[predicted_index])
                all_proba = {
                    str(i): float(p)
                    for i, p in enumerate(proba)
                }

        return {
            "predicted_label": label,
            "confidence": confidence,
            "all_probabilities": all_proba,
            "model_id": record.model_id,
            "modality": "tabular",
        }

    except Exception as exc:
        return {"error": f"Prediction failed: {exc}"}


def _predict_tabular_regression(record, instance: dict) -> dict:
    instance = _normalize_tabular_instance(instance, record)

    model_meta = meta_module.get(record.model_id)
    if model_meta and model_meta.dataset.feature_specs:
        expected = {f.name for f in model_meta.dataset.feature_specs}
        provided = set(instance.keys())
        missing = expected - provided
        missing.discard("instance_id")
        if missing:
            return {"error": f"Missing required features: {sorted(missing)}"}

    try:
        df = pd.DataFrame([instance])
        raw_prediction = record.model.predict(df)[0]

        try:
            predicted_value = float(raw_prediction)
        except (TypeError, ValueError):
            predicted_value = raw_prediction

        return {
            "predicted_value": predicted_value,

            # Compatibility keys for existing frontend/LLM/tests
            "predicted_label": str(predicted_value),
            "confidence": None,
            "all_probabilities": None,

            "model_id": record.model_id,
            "modality": "tabular",
            "model_type": "regressor",
        }

    except Exception as exc:
        return {"error": f"Regression prediction failed: {exc}"}


def _normalize_tabular_instance(instance: dict, record) -> dict:
    """Drop label-like columns and keep only the model's input features."""
    if not isinstance(instance, dict):
        return instance

    cleaned = {
        key: value
        for key, value in instance.items()
        if key.lower() not in _LABEL_COLUMNS
    }

    model_meta = meta_module.get(record.model_id)
    if model_meta and model_meta.dataset.feature_specs:
        feature_names = [f.name for f in model_meta.dataset.feature_specs]
        cleaned = {name: cleaned[name]
                   for name in feature_names if name in cleaned}

    model_feature_count = getattr(record.model, "n_features_in_", None)
    if isinstance(model_feature_count, int) and model_feature_count > 0 and len(cleaned) > model_feature_count:
        ordered_keys = list(cleaned.keys())[:model_feature_count]
        cleaned = {key: cleaned[key] for key in ordered_keys}

    return cleaned


__all__ = ["get_prediction"]
