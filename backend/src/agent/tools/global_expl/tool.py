"""get_global_explanation tool — SHAP global mean |value|."""

from langchain_core.tools import tool

from src.models import loader, metadata as meta_module
from src.xai.tabular import TabularExplainer


@tool
def get_global_explanation() -> dict:
    """Provide a global explanation of overall model behavior.

    Uses SHAP summary on training data to show feature importance globally.
    Falls back to model.feature_importances_ if SHAP fails.

    Returns:
        Dict with: method, feature_importances, top_features, plot_json.
    """
    record = loader.get_active()
    if record is None:
        return {"error": "No model loaded. Please upload a .pkl classifier first."}

    if record.training_data_path is None:
        # Try feature_importances_ fallback
        if hasattr(record.model, "feature_importances_"):
            model_meta = meta_module.get(record.model_id)
            feature_names = (
                [f.name for f in model_meta.dataset.feature_specs]
                if model_meta and model_meta.dataset.feature_specs
                else None
            )
            explainer = TabularExplainer()
            return explainer._feature_importance_fallback(record.model, feature_names)
        return {
            "error": (
                "Training data required for global explanation. "
                "Upload via POST /upload/training-data."
            )
        }

    import pandas as pd

    model_meta = meta_module.get(record.model_id)
    feature_names = (
        [f.name for f in model_meta.dataset.feature_specs]
        if model_meta and model_meta.dataset.feature_specs
        else None
    )

    try:
        df = pd.read_csv(record.training_data_path)
        X = df[feature_names].values if feature_names else df.values
    except Exception as exc:
        return {"error": f"Failed to read training data CSV: {exc}"}

    explainer = TabularExplainer()
    return explainer.global_explain(record.model, X, feature_names=feature_names)


__all__ = ["get_global_explanation"]
