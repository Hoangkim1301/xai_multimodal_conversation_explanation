"""Get prediction tool implementation — modality-aware dispatch."""

import pandas as pd
from langchain_core.tools import tool

from src.agent.model_context import resolve_model
from src.agent.tools.prediction.inputs import (
    missing_feature_names,
    prepare_tabular_instance,
)
from src.models import loader
from src.models import metadata as meta_module
from src.models.loader import ModelRecord

_NUMERIC_DTYPES = {"float", "int", "integer", "number", "bool", "boolean"}
_RAW_TEXT_ERROR = (
    "This tabular model was saved without its preprocessing pipeline. It cannot consume raw "
    "text categories yet. Please upload a pipeline-backed pickle or provide the "
    "already-encoded numeric values expected by the model."
)


@tool(parse_docstring=True)
def get_prediction(instance: dict, model_id: str | None = None) -> dict:
    """Return the model's prediction for one data instance.

    Use when the user asks what the model predicts for given feature values, a text
    or an uploaded image, including what-if requests (pass the modified instance).

    Args:
        instance: The input to analyze. Tabular models take a mapping of feature name to value,
            text models take a mapping with the key "text" holding the string to classify,
            and image models take {} because the chat attachment supplies the image.
        model_id: model_id from the model catalog; omit when only one model exists.
    """
    record = resolve_model(model_id)
    if record is None:
        return {"error": "No model loaded. Please upload a .pkl classifier first."}

    if record.modality in ("image", "text"):
        if record.model_type != "classifier":
            kind = record.modality.capitalize()
            return {
                "error": (
                    f"{kind} prediction currently supports classifiers only, "
                    f"got '{record.model_type}'."
                )
            }
        if record.modality == "image":
            return _predict_image(record, instance)
        return _predict_text(record, instance)

    if record.modality == "tabular":
        if record.model_type in ("classifier", "regressor"):
            return _predict_tabular(record, instance)
        return {"error": f"Unsupported tabular model type: '{record.model_type}'."}

    return {"error": f"Unsupported model modality: '{record.modality}'."}


def _predict_image(record: ModelRecord, instance: dict) -> dict:
    from src.models.instance_store import load_tensor_with_info

    instance_id = instance.get("instance_id")
    if not instance_id:
        return {"error": "Upload an image first via the upload button, then provide instance_id."}

    try:
        import torch

        loaded = load_tensor_with_info(instance_id, preprocessing=record.preprocessing)
        if loaded is None:
            return {"error": f"Instance '{instance_id}' not found or is not an image."}
        tensor, transform_info = loaded
        with torch.no_grad():
            output = record.model(tensor)
        pred_idx = int(torch.argmax(output, dim=1).item())
        return {
            "predicted_label": record.classes[pred_idx] if record.classes else str(pred_idx),
            "confidence": None,
            "all_probabilities": None,
            "model_id": record.model_id,
            "modality": "image",
            "preprocessing_applied": transform_info.to_dict(),
        }
    except Exception as exc:
        return {"error": f"Image prediction failed: {exc}"}


def _predict_text(record: ModelRecord, instance: dict) -> dict:
    text = instance.get("text")
    if not text or not text.strip():
        return {"error": "Please provide text to classify in instance['text']."}

    try:
        from src.xai.text import TextExplainer

        predict_fn = TextExplainer()._build_predict_fn(record.model)
        if predict_fn is None:
            return {"error": "Text prediction not supported for this model type."}
        proba = predict_fn([text])
        pred_idx = int(proba[0].argmax())
        return {
            "predicted_label": record.classes[pred_idx] if record.classes else str(pred_idx),
            "confidence": float(proba[0][pred_idx]) if proba.shape[1] > 1 else None,
            "all_probabilities": None,
            "model_id": record.model_id,
            "modality": "text",
        }
    except Exception as exc:
        return {"error": f"Text prediction failed: {exc}"}


def _predict_tabular(record: ModelRecord, instance: dict) -> dict:
    regression = record.model_type == "regressor"
    instance = prepare_tabular_instance(instance, record)
    missing = missing_feature_names(instance, record)
    if missing:
        return {"error": f"Missing required features: {missing}"}

    try:
        df = pd.DataFrame([instance])
        if not _is_pipeline_model(record.model) and (
            _contains_unencoded_categories(instance, record) or _contains_raw_strings(df)
        ):
            return {"error": _RAW_TEXT_ERROR}

        raw_prediction = record.model.predict(df)[0]
        if regression:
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

        confidence = None
        all_proba = None
        if hasattr(record.model, "predict_proba"):
            proba = record.model.predict_proba(df)[0]
            idx = loader.prediction_class_index(record, raw_prediction)
            if not 0 <= idx < len(proba):
                idx = int(proba.argmax())
            confidence = float(proba[idx])
            all_proba = {loader.probability_label(record, i): float(p) for i, p in enumerate(proba)}

        return {
            "predicted_label": loader.prediction_label(record, raw_prediction),
            "confidence": confidence,
            "all_probabilities": all_proba,
            "model_id": record.model_id,
            "modality": "tabular",
        }
    except Exception as exc:
        kind = "Regression prediction" if regression else "Prediction"
        return {"error": f"{kind} failed: {exc}"}


def _contains_raw_strings(df: pd.DataFrame) -> bool:
    return any(dtype == "object" or str(dtype).startswith("string") for dtype in df.dtypes)


def _contains_unencoded_categories(instance: dict, record: ModelRecord) -> bool:
    model_meta = meta_module.get(record.model_id)
    if not model_meta:
        return False

    spec_map = {spec.name: spec for spec in model_meta.dataset.feature_specs}
    for feature_name, value in instance.items():
        spec = spec_map.get(feature_name)
        if spec is None or spec.dtype.lower() in _NUMERIC_DTYPES:
            continue
        if isinstance(value, str) and value.strip():
            return True
    return False


def _is_pipeline_model(model) -> bool:
    """True for sklearn Pipelines and duck-typed look-alikes (``steps`` and ``named_steps``)."""
    return hasattr(model, "steps") and hasattr(model, "named_steps")


__all__ = ["get_prediction"]
