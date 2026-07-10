"""get_local_explanation tool — modality-aware dispatch."""

from langchain_core.tools import tool

from src.models import loader, metadata as meta_module
from src.xai.image import ImageExplainer
from src.xai.tabular import TabularExplainer
from src.xai.text import TextExplainer


@tool
def get_local_explanation(
    instance: dict, prediction_label: str | None = None
) -> dict:
    """Explain why the model produced a specific prediction for an instance.

    Routes to the appropriate explainer based on the loaded model's modality.

    Args:
        instance: Feature name -> value dict for tabular models.
            For image models: tensor path, base64, or numpy array description.
            For text models: text string under "text" key.
        prediction_label: Optional expected label. Inferred if not provided.

    Returns:
        Dict with explanation-specific keys per modality:
        - tabular: method, predicted_label, feature_importances,
            top_positive, top_negative, plot_json
        - image: method, predicted_label, heatmap_b64, overlay_b64, top_regions
        - text: method, predicted_label, tokens, weights, highlighted_text
    """
    record = loader.get_active()
    if record is None:
        return {"error": "No model loaded. Please upload a .pkl classifier first."}

    if record.modality == "image":
        from src.models.instance_store import get_latest_instance_id, load_tensor
        instance_id = instance.get("instance_id") if isinstance(
            instance, dict) else None
        if not instance_id:
            instance_id = get_latest_instance_id()
        if not instance_id:
            return {"error": "Upload an image first via the upload button, then provide instance_id."}
        tensor = load_tensor(instance_id, preprocessing=record.preprocessing)
        if tensor is None:
            return {"error": f"Instance '{instance_id}' not found."}
        explainer = ImageExplainer()
        result = explainer.explain(record.model, tensor)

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
        result = explainer.explain(
            record.model,
            instance,
            training_data=training_data,
            method="lime",
            feature_names=feature_names,
            record=record,
        )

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
