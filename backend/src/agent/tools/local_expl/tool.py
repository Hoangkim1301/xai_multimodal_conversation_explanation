"""get_local_explanation tool — modality-aware dispatch."""

from langchain_core.tools import tool
from src.agent.model_context import resolve_model
from src.models import loader
from src.models import metadata as meta_module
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
        from src.models.instance_store import load_image, load_tensor_with_info

        instance_id = instance.get("instance_id") if isinstance(instance, dict) else None
        if not instance_id:
            return {"error": "Attach an image in this chat before requesting an explanation."}
        try:
            loaded = load_tensor_with_info(instance_id, preprocessing=record.preprocessing)
        except Exception as exc:
            return {"error": f"Image preprocessing failed: {exc}"}
        if loaded is None:
            return {"error": f"Instance '{instance_id}' not found."}
        tensor, transform_info = loaded
        original_image = load_image(instance_id, color_mode="rgb")
        explainer = ImageExplainer()
        result = explainer.explain(
            record.model,
            tensor,
            method=method or "auto",
            original_image=original_image,
            transform_info=transform_info.to_dict(),
        )

        if "predicted_label" not in result:
            try:
                import torch

                with torch.no_grad():
                    raw_pred = record.model(tensor)
                    pred_idx = int(torch.argmax(raw_pred, dim=1).item())
                    if record.classes:
                        result["predicted_label"] = str(record.classes[pred_idx])
                    else:
                        result["predicted_label"] = str(pred_idx)
            except Exception:  # noqa: S110 — optional predicted-label enrichment must not fail explanation.
                pass

        if "error" not in result:
            result["preprocessing_applied"] = transform_info.to_dict()

        return result

    if record.modality == "text":
        explainer = TextExplainer()
        text_input = instance.get("text", str(instance)) if isinstance(instance, dict) else instance
        return explainer.explain(record.model, text_input)

    # tabular / unknown — existing logic
    model_meta = meta_module.get(record.model_id)
    feature_names = (
        [f.name for f in model_meta.dataset.feature_specs]
        if model_meta and model_meta.dataset.feature_specs
        else list(instance.keys())
    )

    explainer = TabularExplainer()

    # Load training data for SHAP (if available)
    training_data = None
    if record.training_data_path:
        import pandas as pd

        try:
            df = pd.read_csv(record.training_data_path)
            training_data = df[feature_names] if feature_names else df
        except Exception:
            training_data = None

    preferred_tabular = (method or "shap").strip().lower()
    if preferred_tabular not in ("shap", "lime"):
        preferred_tabular = "shap"

    result = explainer.explain(
        record.model,
        instance,
        training_data=training_data,
        method=preferred_tabular,
        feature_names=feature_names,
        record=record,
    )

    # SHAP failed → try LIME
    if preferred_tabular == "shap" and "error" in result and "method" in result:
        result = explainer.explain(
            record.model,
            instance,
            training_data=training_data,
            method="lime",
            feature_names=feature_names,
            record=record,
        )

    # Add prediction info. The raw prediction is a class value, not an index: resolve it
    # through the model's classes_ (same helper as get_prediction).
    import pandas as pd

    raw_pred = None
    try:
        df = pd.DataFrame([instance], columns=feature_names)
        raw_pred = record.model.predict(df)[0]
    # Optional predicted-label enrichment: a failed predict must not fail the explanation.
    except Exception:  # noqa: S110
        raw_pred = None
    if raw_pred is not None:
        result["predicted_label"] = loader.prediction_label(record, raw_pred)

    return result


__all__ = ["get_local_explanation"]
