"""LLM opinion tool â€” optional second view for text/tabular instances."""

import json
import math
import re

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool

from src.agent.llm_factory import create_llm
from src.agent.message_utils import message_content_to_text
from src.agent.model_context import resolve_model
from src.agent.tools.prediction.inputs import (
    coerce_tabular_instance,
    normalize_tabular_instance,
)
from src.models import metadata as meta_module

_SUPPORTED_MODALITIES = {"tabular", "text"}
_CONFIDENCE_LEVELS = {"low", "medium", "high", "unknown"}


@tool(parse_docstring=True)
def get_llm_opinion(instance: dict, model_id: str | None = None) -> dict:
    """Return a separate LLM opinion for the current uploaded model's inputs.

    Use when the user explicitly asks for an LLM opinion, a second view or a hybrid
    analysis on a tabular or text model. It is not the uploaded model's prediction.

    Args:
        instance: The input to analyze. Tabular models take a mapping of feature name to value
            and text models take a mapping with the key "text" holding the string to classify.
            Image models are not supported by this tool.
        model_id: model_id from the model catalog; omit when only one model exists.
    """
    record = resolve_model(model_id)
    if record is None:
        return {"error": "No model loaded. Please upload a .pkl classifier first."}

    if record.modality == "text" and record.model_type != "classifier":
        return {
            "error": (
                "LLM opinion for text currently supports classifiers only, "
                f"got '{record.model_type}'."
            )
        }

    if record.modality not in _SUPPORTED_MODALITIES:
        return {"error": "LLM opinion is only supported for tabular and text models."}

    if record.modality == "tabular" and record.model_type not in {"classifier", "regressor"}:
        return {"error": f"Unsupported tabular model type for LLM opinion: '{record.model_type}'."}

    model_meta = meta_module.get(record.model_id)
    if record.modality == "tabular":
        instance = normalize_tabular_instance(instance, record)
        instance = coerce_tabular_instance(instance, record)

        if model_meta and model_meta.dataset.feature_specs:
            expected = {f.name for f in model_meta.dataset.feature_specs}
            provided = set(instance.keys())
            missing = expected - provided
            missing.discard("instance_id")
            if missing:
                return {"error": f"Missing required features: {sorted(missing)}"}

    text_input = None
    if record.modality == "text":
        text_input = _extract_text_instance(instance)
        if text_input is None:
            return {"error": "Please provide text to classify in instance['text']."}

    try:
        llm = create_llm().with_config({"tags": ["nostream"]})
        response = llm.invoke(_build_messages(record, instance, model_meta, text_input))
        text = message_content_to_text(getattr(response, "content", response))
        payload = _parse_json_payload(text)
        error = _validate_payload(payload, record)
    except Exception as exc:
        return {"error": f"LLM opinion failed: {exc}"}

    if error is not None:
        return {"error": error}

    return {
        "opinion_label": payload["opinion_label"],
        "opinion_value": payload.get("opinion_value"),
        "confidence_level": payload["confidence_level"],
        "rationale": payload["rationale"],
        "alternatives": payload.get("alternatives", []),
        "warning": ("LLM opinion only. This is not the uploaded model's prediction."),
        "model_id": record.model_id,
        "modality": record.modality,
        "model_type": record.model_type,
        "basis": "llm_only",
    }


def _build_messages(record, instance: dict, model_meta, text_input: str | None):
    classes = ", ".join(record.classes or [])
    feature_specs = []
    if model_meta and model_meta.dataset.feature_specs:
        feature_specs = [f"{spec.name} ({spec.dtype})" for spec in model_meta.dataset.feature_specs]

    instance_summary = (
        json.dumps(instance, ensure_ascii=True, sort_keys=True)
        if record.modality == "tabular"
        else text_input or ""
    )

    system = (
        "You are giving an independent LLM opinion about a user-provided input. "
        "Do not claim to be the uploaded classifier. "
        "Return only valid JSON with keys: opinion_label, opinion_value, "
        "confidence_level, rationale, alternatives. "
        "confidence_level must be one of low, medium, high, unknown. "
        "If classes are provided, choose opinion_label from them. "
        "If classes are not provided, treat the task as regression: return a "
        "numeric opinion_value and set opinion_label to the string form of that value."
    )
    if classes:
        system += f" Available classes: {classes}."
    if feature_specs:
        system += f" Feature schema: {', '.join(feature_specs)}."

    user = {
        "modality": record.modality,
        "instance": instance_summary,
        "available_classes": record.classes or [],
        "dataset_name": getattr(model_meta.dataset, "name", None) if model_meta else None,
    }
    return [
        SystemMessage(content=system),
        HumanMessage(content=json.dumps(user, ensure_ascii=True, indent=2)),
    ]


def _extract_text_instance(instance) -> str | None:
    text = instance.get("text") if isinstance(instance, dict) else str(instance)
    if not text or not str(text).strip():
        return None
    return str(text)


def _parse_json_payload(content) -> dict:
    if isinstance(content, dict):
        return content

    if content is None:
        raise ValueError("Empty LLM response.")

    text = str(content).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.S)
        if match:
            return json.loads(match.group(0))
        raise


def _validate_payload(payload: dict, record) -> str | None:
    if not isinstance(payload, dict):
        return "LLM response must be a JSON object."

    required = ["opinion_label", "confidence_level", "rationale"]
    missing = [key for key in required if key not in payload]
    if missing:
        return f"Missing required fields in LLM response: {missing}"

    if not isinstance(payload["rationale"], str) or not payload["rationale"].strip():
        return "LLM response rationale must be a non-empty string."

    confidence = str(payload["confidence_level"]).strip().lower()
    if confidence not in _CONFIDENCE_LEVELS:
        return "LLM response confidence_level must be one of low, medium, high, unknown."

    if record.classes:
        allowed = {str(cls) for cls in record.classes}
        if str(payload["opinion_label"]) not in allowed:
            return "LLM response opinion_label must be one of the uploaded model classes."
    elif record.model_type == "regressor":
        if "opinion_value" not in payload:
            return "LLM response for a regressor must include a numeric opinion_value."
        try:
            opinion_value = float(payload["opinion_value"])
        except (TypeError, ValueError, OverflowError):
            return "LLM response opinion_value must be numeric for regressors."
        if not math.isfinite(opinion_value):
            return "LLM response opinion_value must be a finite number."
        payload["opinion_value"] = opinion_value
        payload["opinion_label"] = str(opinion_value)

    alternatives = payload.get("alternatives", [])
    if alternatives is not None and not isinstance(alternatives, list):
        return "LLM response alternatives must be a list of strings."

    payload["confidence_level"] = confidence
    payload["alternatives"] = [str(item) for item in alternatives] if alternatives else []
    if payload.get("opinion_value") is not None:
        try:
            opinion_value = float(payload["opinion_value"])
        except (TypeError, ValueError, OverflowError):
            opinion_value = None
        if opinion_value is not None and not math.isfinite(opinion_value):
            return "LLM response opinion_value must be a finite number."
        payload["opinion_value"] = opinion_value
    payload["opinion_label"] = str(payload["opinion_label"])
    payload["rationale"] = str(payload["rationale"]).strip()
    return None


__all__ = ["get_llm_opinion"]
