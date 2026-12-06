"""get_local_explanation tool — modality-aware dispatch."""

import pandas as pd
from langchain_core.tools import tool

from src.agent.model_context import resolve_model
from src.agent.tools._common import load_training_frame, metadata_feature_names
from src.models import loader
from src.models.loader import ModelRecord
from src.xai.image import ImageExplainer
from src.xai.tabular import TabularExplainer
from src.xai.text import TextExplainer


@tool(parse_docstring=True)
def get_local_explanation(
    instance: dict,
    prediction_label: str | None = None,
    method: str | None = None,
    model_id: str | None = None,
) -> dict:
    """Explain why the model produced a specific prediction for an instance.

    Use when the user asks why the model predicted what it did for a given input.

    Args:
        instance: The input to analyze. Tabular models take a mapping of feature name to value,
            text models take a mapping with the key "text" holding the string to classify,
            and image models take {} because the chat attachment supplies the image.
        prediction_label: Optional predicted label (use a class label from the model
            catalog). Informational only, because the explanation is always for the model's own
            prediction on the instance and this value does not change it.
        method: Optional attribution method override. For image models, supports "auto"
            (default GEFA), "gefa", "integrated_gradients", "gradcam", "occlusion", or "lime";
            for tabular models, "shap" or "lime". Omit unless the user asks for a specific method.
        model_id: model_id from the model catalog; omit when only one model exists.
    """
    record = resolve_model(model_id)
    if record is None:
        return {"error": "No model loaded. Please upload a .pkl classifier first."}

    if record.modality == "image":
        return _local_image(record, instance, method)
    if record.modality == "text":
        return TextExplainer().explain(record.model, instance.get("text", str(instance)))
    return _local_tabular(record, instance, method)


def _local_image(record: ModelRecord, instance: dict, method: str | None) -> dict:
    from src.models.instance_store import load_image, load_tensor_with_info

    instance_id = instance.get("instance_id")
    if not instance_id:
        return {"error": "Attach an image in this chat before requesting an explanation."}
    try:
        loaded = load_tensor_with_info(instance_id, preprocessing=record.preprocessing)
    except Exception as exc:
        return {"error": f"Image preprocessing failed: {exc}"}
    if loaded is None:
        return {"error": f"Instance '{instance_id}' not found."}
    tensor, transform_info = loaded

    result = ImageExplainer().explain(
        record.model,
        tensor,
        method=method or "auto",
        original_image=load_image(instance_id, color_mode="rgb"),
        transform_info=transform_info.to_dict(),
    )

    if "predicted_label" not in result:
        try:
            import torch

            with torch.no_grad():
                output = record.model(tensor)
            pred_idx = int(torch.argmax(output, dim=1).item())
            result["predicted_label"] = (
                str(record.classes[pred_idx]) if record.classes else str(pred_idx)
            )
        except Exception:  # noqa: S110 — the predicted label is optional enrichment.
            pass

    if "error" not in result:
        result["preprocessing_applied"] = transform_info.to_dict()
    return result


def _local_tabular(record: ModelRecord, instance: dict, method: str | None) -> dict:
    feature_names = metadata_feature_names(record) or list(instance.keys())
    training_data = load_training_frame(record, feature_names)

    preferred = (method or "shap").strip().lower()
    if preferred not in ("shap", "lime"):
        preferred = "shap"

    explainer = TabularExplainer()
    result = explainer.explain(
        record.model,
        instance,
        training_data=training_data,
        method=preferred,
        feature_names=feature_names,
        record=record,
    )
    # SHAP failed: fall back to LIME.
    if preferred == "shap" and "error" in result and "method" in result:
        result = explainer.explain(
            record.model,
            instance,
            training_data=training_data,
            method="lime",
            feature_names=feature_names,
            record=record,
        )

    try:
        raw_pred = record.model.predict(pd.DataFrame([instance], columns=feature_names))[0]
    except Exception:
        # A failed predict must not fail the explanation; the label is just omitted.
        raw_pred = None
    if raw_pred is not None:
        result["predicted_label"] = loader.prediction_label(record, raw_pred)
    return result


__all__ = ["get_local_explanation"]
