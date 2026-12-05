"""explain_why_not tool — contrastive analysis across modalities."""

from langchain_core.tools import tool
from src.agent.model_context import resolve_model
from src.models import metadata as meta_module
from src.xai.tabular import TabularExplainer


@tool(parse_docstring=True)
def explain_why_not(
    instance: dict,
    expected_label: str,
    method: str | None = None,
    model_id: str | None = None,
) -> dict:
    """Explain why an expected label was not predicted for an instance.

    Use when the user asks why the model did not predict a specific label ("why not Y?").

    Args:
        instance: The input to analyze. Tabular models take a mapping of feature name to value,
            text models take a mapping with the key "text" holding the string to classify,
            and image models take {} because the chat attachment supplies the image.
        expected_label: The label the user expected instead (use a class label from the model
            catalog).
        method: Optional attribution method override for image models: "auto" (default GEFA),
            "gefa", "integrated_gradients", "gradcam", "occlusion", or "lime". Omit unless the
            user asks for a specific method.
        model_id: model_id from the model catalog; omit when only one model exists.
    """
    record = resolve_model(model_id)
    if record is None:
        return {"error": "No model loaded. Please upload a .pkl classifier first."}

    if record.modality == "image":
        return _why_not_image(record, instance, expected_label, method=method)
    if record.modality == "text":
        return _why_not_text(record, instance, expected_label)

    return _why_not_tabular(record, instance, expected_label)


def _resolve_label_index(label: str, record) -> int | None:
    """Map an expected label to its class index.

    When the record knows its classes, only a label that matches a class resolves; an integer
    string is not a positional index then (``"1"`` with classes ``["good", "bad"]`` is unknown).
    The index fallback applies only when no classes are known.
    """
    classes = record.classes
    if classes:
        for i, cls in enumerate(classes):
            if str(cls) == str(label):
                return i
        return None
    try:
        return int(label)
    except (ValueError, TypeError):
        return None


def _label_for_index(idx: int, record) -> str:
    classes = record.classes
    if classes and 0 <= idx < len(classes):
        return str(classes[idx])
    return str(idx)


def _why_not_image(record, instance: dict, expected_label: str, method: str | None = None) -> dict:
    from src.models.instance_store import load_image
    from src.xai.image import ImageExplainer

    instance_id = instance.get("instance_id") if isinstance(instance, dict) else None
    if not instance_id:
        return {"error": "Upload an image first via the upload button, then provide instance_id."}

    from src.models.instance_store import load_tensor_with_info

    try:
        loaded = load_tensor_with_info(instance_id, preprocessing=record.preprocessing)
    except Exception as exc:
        return {"error": f"Image preprocessing failed: {exc}"}
    if loaded is None:
        return {"error": f"Instance '{instance_id}' not found or is not an image."}
    tensor, transform_info = loaded
    original_image = load_image(instance_id, color_mode="rgb")

    expected_idx = _resolve_label_index(expected_label, record)
    if expected_idx is None:
        return {
            "error": (
                f"Expected label '{expected_label}' not found in model classes: {record.classes}"
            )
        }

    try:
        import torch

        with torch.no_grad():
            output = record.model(tensor)
        actual_idx = int(torch.argmax(output, dim=1).item())
        actual_label = _label_for_index(actual_idx, record)
    except Exception as exc:
        return {"error": f"Image prediction failed: {exc}"}

    if actual_idx == expected_idx:
        return {
            "modality": "image",
            "actual_prediction": actual_label,
            "expected_label": expected_label,
            "note": "The actual prediction already matches the expected label.",
            "preprocessing_applied": transform_info.to_dict(),
        }

    explainer = ImageExplainer()
    result = explainer.explain(
        record.model,
        tensor,
        target_class=expected_idx,
        method=method or "auto",
        original_image=original_image,
        transform_info=transform_info.to_dict(),
    )
    if "error" in result:
        return result

    result["modality"] = "image"
    result["method"] = f"{result.get('method', 'image')}_contrastive"
    result["actual_prediction"] = actual_label
    result["expected_label"] = expected_label
    result["predicted_label"] = actual_label
    result["note"] = (
        f"The heatmap highlights regions the model associates with "
        f"'{expected_label}'. Weak activation there explains why it "
        f"predicted '{actual_label}' instead."
    )
    result["preprocessing_applied"] = transform_info.to_dict()
    return result


def _why_not_text(record, instance: dict, expected_label: str) -> dict:
    from src.xai.text import TextExplainer

    text = instance.get("text") if isinstance(instance, dict) else str(instance)
    if not text or not text.strip():
        return {"error": "Please provide text to classify in instance['text']."}

    expected_idx = _resolve_label_index(expected_label, record)
    if expected_idx is None:
        return {
            "error": (
                f"Expected label '{expected_label}' not found in model classes: {record.classes}"
            )
        }

    explainer = TextExplainer()

    try:
        predict_fn = explainer._build_predict_fn(record.model)
        if predict_fn is None:
            return {"error": "Text prediction not supported for this model type."}
        proba = predict_fn([text])
        actual_idx = int(proba[0].argmax())
        actual_label = _label_for_index(actual_idx, record)
    except Exception as exc:
        return {"error": f"Text prediction failed: {exc}"}

    if actual_idx == expected_idx:
        return {
            "modality": "text",
            "actual_prediction": actual_label,
            "expected_label": expected_label,
            "note": "The actual prediction already matches the expected label.",
        }

    result = explainer.explain(record.model, text, target_class=expected_idx, method="lime")
    if "error" in result:
        return result

    tokens = result.get("tokens", [])
    weights = result.get("weights", [])

    opposing_tokens = [
        {"token": tok, "weight": float(w)}
        for tok, w in zip(tokens, weights, strict=False)
        if float(w) < 0
    ]
    supporting_tokens = [
        {"token": tok, "weight": float(w)}
        for tok, w in zip(tokens, weights, strict=False)
        if float(w) > 0
    ]
    opposing_tokens.sort(key=lambda x: x["weight"])
    supporting_tokens.sort(key=lambda x: x["weight"], reverse=True)

    result["modality"] = "text"
    result["method"] = "lime_contrastive"
    result["actual_prediction"] = actual_label
    result["expected_label"] = expected_label
    result["predicted_label"] = actual_label
    result["opposing_tokens"] = opposing_tokens
    result["supporting_tokens"] = supporting_tokens
    result["note"] = (
        f"Tokens are scored toward '{expected_label}'. Red (negative) tokens "
        f"pushed the model away from it, explaining why it predicted "
        f"'{actual_label}' instead."
    )
    return result


def _why_not_tabular(record, instance: dict, expected_label: str) -> dict:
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
            training_data = df[feature_names] if feature_names else df
        except Exception:
            training_data = None

    explainer = TabularExplainer()
    result = explainer.contrastive_explain(
        record.model,
        instance,
        expected_label,
        training_data=training_data,
        feature_names=feature_names,
        class_labels=record.classes,
    )
    if isinstance(result, dict) and "error" not in result:
        result.setdefault("modality", "tabular")
    return result


__all__ = ["explain_why_not"]
