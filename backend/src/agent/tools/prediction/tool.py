"""Get prediction tool implementation — modality-aware dispatch."""

import pandas as pd
from langchain_core.tools import tool

from src.models import loader, metadata as meta_module


_LABEL_COLUMNS = {"target", "label", "labels", "class", "classes", "outcome", "y"}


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

    if record.model_type != "classifier":
        return {
            "error": f"Loaded model is a '{record.model_type}', not a classifier."
        }

    if record.modality == "image":
        return _predict_image(record, instance)
    if record.modality == "text":
        return _predict_text(record, instance)

    return _predict_tabular(record, instance)


def _predict_image(record, instance: dict) -> dict:
    from src.models.instance_store import get_latest_instance_id, load_tensor

    instance_id = instance.get("instance_id") if isinstance(instance, dict) else None
    if not instance_id:
        instance_id = get_latest_instance_id()
    if not instance_id:
        return {"error": "Upload an image first via the upload button, then provide instance_id."}

    tensor = load_tensor(instance_id, preprocessing=record.preprocessing)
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
    text = instance.get("text") if isinstance(instance, dict) else str(instance)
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
    instance = _coerce_tabular_instance(instance, record)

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
        if _contains_raw_strings(df) and not _is_pipeline_model(record.model):
            return {
                "error": (
                    "This tabular model was saved without its preprocessing "
                    "pipeline. It cannot consume raw text categories yet. "
                    "Please upload a pipeline-backed pickle or provide the "
                    "already-encoded numeric values expected by the model."
                )
            }

        raw_prediction = record.model.predict(df)[0]

        label = _label_from_prediction(record, raw_prediction)

        all_proba = None
        confidence = None
        if hasattr(record.model, "predict_proba"):
            proba = record.model.predict_proba(df)[0]
            idx = _probability_index(record, raw_prediction, proba)
            confidence = float(proba[idx])
            all_proba = {
                _probability_label(record, i): float(p)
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
        cleaned = {name: cleaned[name] for name in feature_names if name in cleaned}

    model_feature_count = getattr(record.model, "n_features_in_", None)
    if isinstance(model_feature_count, int) and model_feature_count > 0 and len(cleaned) > model_feature_count:
        ordered_keys = list(cleaned.keys())[:model_feature_count]
        cleaned = {key: cleaned[key] for key in ordered_keys}

    return cleaned


def _coerce_tabular_instance(instance: dict, record) -> dict:
    """Convert numeric-looking string values according to dataset metadata.

    Categorical feature values stay as strings so saved preprocessing pipelines
    can encode them at prediction time.
    """
    if not isinstance(instance, dict):
        return instance

    model_meta = meta_module.get(record.model_id)
    if not model_meta or not model_meta.dataset.feature_specs:
        return instance

    spec_map = {spec.name: spec for spec in model_meta.dataset.feature_specs}
    coerced = dict(instance)
    for feature_name, value in instance.items():
        spec = spec_map.get(feature_name)
        if spec is None or value is None or isinstance(value, (int, float)):
            continue
        if not isinstance(value, str):
            continue

        stripped = value.strip()
        if stripped == "":
            continue

        if spec.dtype == "float":
            try:
                coerced[feature_name] = float(stripped)
            except (TypeError, ValueError):
                pass
        elif spec.dtype == "int":
            try:
                coerced[feature_name] = int(float(stripped))
            except (TypeError, ValueError):
                pass

    return coerced


def _contains_raw_strings(df: pd.DataFrame) -> bool:
    for dtype in df.dtypes:
        if dtype == "object" or str(dtype).startswith("string"):
            return True
    return False


def _is_pipeline_model(model) -> bool:
    try:
        from sklearn.pipeline import Pipeline

        if isinstance(model, Pipeline):
            return True
    except ImportError:
        pass

    return hasattr(model, "steps") and hasattr(model, "named_steps")


def _model_classes(record) -> list:
    return loader.get_classes(record)


def _label_from_prediction(record, raw_prediction) -> str:
    return loader.prediction_label(record, raw_prediction)


def _probability_label(record, index: int) -> str:
    return loader.probability_label(record, index)


def _probability_index(record, raw_prediction, proba) -> int:
    index = loader.prediction_class_index(record, raw_prediction)
    if 0 <= index < len(proba):
        return index
    return int(proba.argmax())


__all__ = ["get_prediction"]
