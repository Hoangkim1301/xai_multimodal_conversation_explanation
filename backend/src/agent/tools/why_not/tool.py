"""explain_why_not tool — contrastive SHAP analysis."""

from langchain_core.tools import tool

from src.models import loader, metadata as meta_module
from src.xai.tabular import TabularExplainer


@tool
def explain_why_not(instance: dict, expected_label: str) -> dict:
    """Explain why an expected label was not predicted for an instance.

    Uses contrastive SHAP analysis to separate features into opposing
    (those that push away from the expected label) and supporting
    (those that align with the expected label).

    Args:
        instance: Feature name -> value dict.
            Example: {"glucose": 148, "bmi": 33.6, "age": 50}
        expected_label: The label the user expected the model to predict.
            Example: "positive", "setosa", "malignant"

    Returns:
        Dict with keys: actual_prediction, expected_label,
        opposing_features, supporting_features, method.
    """
    record = loader.get_active()
    if record is None:
        return {"error": "No model loaded. Please upload a .pkl classifier first."}

    if record.modality in ("image", "text"):
        return {
            "error": f"explain_why_not is not supported for {record.modality} models yet."
        }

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
            training_data = df[feature_names].values if feature_names else df.values
        except Exception:
            training_data = None

    explainer = TabularExplainer()
    return explainer.contrastive_explain(
        record.model,
        instance,
        expected_label,
        training_data=training_data,
        feature_names=feature_names,
        class_labels=record.classes,
    )


__all__ = ["explain_why_not"]
