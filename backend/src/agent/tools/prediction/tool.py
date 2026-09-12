"""Get prediction tool implementation — modality-aware dispatch."""

import pandas as pd
from langchain_core.tools import tool

from src.agent.tools.prediction.inputs import (
    coerce_tabular_instance,
    normalize_tabular_instance,
)
from src.agent.model_context import resolve_model
from src.models import loader, metadata as meta_module


@tool
def get_prediction(instance: dict, model_id: str | None = None) -> dict:
    """Return the model's prediction for one data instance.

    Use this tool when the user asks what the model predicts for a specific
    set of feature values, a text string, or an uploaded image.

    Args:
        instance: One of the following shapes:
          - Tabular: {"feature_name": value, ...}
          - Text: {"text": "string to classify"}
          - Image: {} (the chat attachment runtime supplies the current instance_id)

    Returns:
        A dict with keys: predicted_label, confidence, all_probabilities,
        model_id, modality.
    """
    record = resolve_model(model_id)
    if record is None:
        return {"error": "No model loaded. Please upload a .pkl classifier first."}

    if record.modality == "image":
        if record.model_type != "classifier":
            return {
                "error": (
                    "Image prediction currently supports classifiers only, "
                    f"got '{record.model_type}'."
                )
            }
        return _predict_image(record, instance)

    if record.modality == "text":
        if record.model_type != "classifier":
            return {
                "error": (
                    "Text prediction currently supports classifiers only, "
                    f"got '{record.model_type}'."
                )
            }
        return _predict_text(record, instance)

    if record.modality == "tabular":
        if record.model_type == "classifier":
            return _predict_tabular(record, instance)
        if record.model_type == "regressor":
            return _predict_tabular_regression(record, instance)
        return {"error": f"Unsupported tabular model type: '{record.model_type}'."}

    return {"error": f"Unsupported model modality: '{record.modality}'."}



def _predict_image(record, instance: dict) -> dict:
    from src.models.instance_store import load_tensor_with_info

    instance_id = instance.get("instance_id") if isinstance(instance, dict) else None
    if not instance_id:
        return {"error": "Upload an image first via the upload button, then provide instance_id."}

    try:
        loaded = load_tensor_with_info(instance_id, preprocessing=record.preprocessing)
        if loaded is None:
            return {"error": f"Instance '{instance_id}' not found or is not an image."}
        tensor, transform_info = loaded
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
            "preprocessing_applied": transform_info.to_dict(),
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
        if (
            not _is_pipeline_model(record.model)
            and (_contains_unencoded_categories(instance, record) or _contains_raw_strings(df))
        ):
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


def _predict_tabular_regression(record, instance: dict) -> dict:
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
        if (
            not _is_pipeline_model(record.model)
            and (_contains_unencoded_categories(instance, record) or _contains_raw_strings(df))
        ):
            return {
                "error": (
                    "This tabular model was saved without its preprocessing "
                    "pipeline. It cannot consume raw text categories yet. "
                    "Please upload a pipeline-backed pickle or provide the "
                    "already-encoded numeric values expected by the model."
                )
            }

        raw_prediction = record.model.predict(df)[0]
        try:
            predicted_value = float(raw_prediction)
        except (TypeError, ValueError):
            predicted_value = raw_prediction

        return {
            "predicted_value": predicted_value,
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
    return normalize_tabular_instance(instance, record)


def _coerce_tabular_instance(instance: dict, record) -> dict:
    return coerce_tabular_instance(instance, record)


def _contains_raw_strings(df: pd.DataFrame) -> bool:
    for dtype in df.dtypes:
        if dtype == "object" or str(dtype).startswith("string"):
            return True
    return False


def _contains_unencoded_categories(instance: dict, record) -> bool:
    if not isinstance(instance, dict):
        return False

    model_meta = meta_module.get(record.model_id)
    if not model_meta or not model_meta.dataset.feature_specs:
        return False

    numeric_dtypes = {"float", "int", "integer", "number", "bool", "boolean"}
    spec_map = {spec.name: spec for spec in model_meta.dataset.feature_specs}

    for feature_name, value in instance.items():
        spec = spec_map.get(feature_name)
        if spec is None or spec.dtype.lower() in numeric_dtypes or value is None:
            continue
        if isinstance(value, str) and value.strip():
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
