"""explain_how_to_still_be_this tool — stability search."""

from langchain_core.tools import tool

from src.models import loader, metadata as meta_module
from src.xai.counterfactual import CounterfactualExplainer


@tool
def explain_how_to_still_be_this(instance: dict) -> dict:
    """Identify changes that would preserve the current prediction.

    Perturbs each feature independently to find which ones can vary
    without flipping the model's decision.

    Args:
        instance: Feature name -> value dict.
            Example: {"glucose": 148, "bmi": 33.6, "age": 50}

    Returns:
        Dict with keys: current_prediction, stable_features,
        sensitive_features.
    """
    record = loader.get_active()
    if record is None:
        return {"error": "No model loaded. Please upload a .pkl classifier first."}
    if record.modality != "tabular":
        return {
            "error": (
                "Stability analysis is currently only supported for tabular "
                "models."
            )
        }

    model_meta = meta_module.get(record.model_id)
    feature_names = (
        [f.name for f in model_meta.dataset.feature_specs]
        if model_meta and model_meta.dataset.feature_specs
        else list(instance.keys())
    )

    explainer = CounterfactualExplainer()
    return explainer.stability_search(
        record.model,
        instance,
        feature_names=feature_names,
    )


__all__ = ["explain_how_to_still_be_this"]
