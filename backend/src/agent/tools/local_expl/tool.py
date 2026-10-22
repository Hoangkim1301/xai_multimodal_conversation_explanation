"""get_local_explanation tool — modality-aware dispatch."""

from langchain_core.tools import tool

from src.agent.model_context import resolve_model
from src.models import loader, metadata as meta_module
from src.xai.image import ImageExplainer
from src.xai.tabular import TabularExplainer
from src.xai.text import TextExplainer


@tool
def get_local_explanation(
    instance: dict, prediction_label: str | None = None, model_id: str | None = None
) -> dict:
    """Explain why the model produced a specific prediction for an instance.

    Routes to the appropriate explainer based on the loaded model's modality.

    Args:
        instance: Feature name -> value dict for tabular models.
            For image models: {}. The chat attachment runtime supplies the current image.
            For text models: text string under "text" key.
        prediction_label: Optional expected label. Inferred if not provided.

    Returns:
        Dict with explanation-specific keys per modality:
        - tabular: method, predicted_label, feature_importances,
            top_positive, top_negative, plot_json
        - image: method, predicted_label, heatmap_b64, overlay_b64, top_regions
        - text: method, predicted_label, tokens, weights, highlighted_text
    """
    record = resolve_model(model_id)
    if record is None:
        return {"error": "No model loaded. Please upload a .pkl classifier first."}

    if record.modality == "image":
        from src.models.instance_store import load_image, load_tensor_with_info
        instance_id = instance.get("instance_id") if isinstance(
            instance, dict) else None
        if not instance_id:
            return {"error": "Attach an image in this chat before requesting an explanation."}
        try:
            loaded = load_tensor_with_info(
                instance_id, preprocessing=record.preprocessing)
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
                        result["predicted_label"] = str(
                            record.classes[pred_idx])
                    else:
                        result["predicted_label"] = str(pred_idx)
            except Exception:
                pass

        if "error" not in result:
            result["preprocessing_applied"] = transform_info.to_dict()

        return result

    if record.modality == "text":
        explainer = TextExplainer()
        text_input = instance.get("text", str(instance)) if isinstance(
            instance, dict) else instance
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

    result = explainer.explain(
        record.model,
        instance,
        training_data=training_data,
        method="shap",
        feature_names=feature_names,
        record=record,
    )

    # SHAP failed → try LIME
    if "error" in result and "method" in result:
        shap_error = result["error"]

        result = explainer.explain(
            record.model,
            instance,
            training_data=training_data,
            method="lime",
            feature_names=feature_names,
            record=record,
        )

        if "error" not in result:
            result["fallback_from"] = "shap"
            result["fallback_reason"] = shap_error

    # Add prediction info
    import pandas as pd

    try:
        df = pd.DataFrame([instance], columns=feature_names)
        raw_pred = record.model.predict(df)[0]
        if record.classes:
            result["predicted_label"] = str(record.classes[int(raw_pred)])
        else:
            result["predicted_label"] = str(raw_pred)
    except Exception:
        pass

    return result


__all__ = ["get_local_explanation"]
