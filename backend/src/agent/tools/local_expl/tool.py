"""get_local_explanation tool — SHAP local + LIME fallback."""

from langchain_core.tools import tool

from src.models import loader, metadata as meta_module
from src.xai.tabular import TabularExplainer


@tool
def get_local_explanation(instance: dict, prediction_label: str = None) -> dict:
    """Explain why the model produced a specific prediction for an instance.

    Uses SHAP (Tree/Linear/Kernel) as primary method with LIME fallback.

    Args:
        instance: Feature name -> value dict.
            Example: {"sepal_length": 5.1, "sepal_width": 3.5}
        prediction_label: Optional expected label. Inferred if not provided.

    Returns:
        Dict with: method, predicted_label, feature_importances,
        top_positive, top_negative, plot_json.
    """
    record = loader.get_active()
    if record is None:
        return {"error": "No model loaded. Please upload a .pkl classifier first."}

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
            training_data = df[feature_names].values if feature_names else df.values
        except Exception:
            training_data = None

    result = explainer.explain(
        record.model,
        instance,
        training_data=training_data,
        method="shap",
        feature_names=feature_names,
    )

    # SHAP failed → try LIME
    if "error" in result and "method" in result:
        result = explainer.explain(
            record.model,
            instance,
            training_data=None,
            method="lime",
            feature_names=feature_names,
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
