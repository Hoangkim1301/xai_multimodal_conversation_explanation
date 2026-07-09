"""explain_how_to_be_that tool — counterfactual suggestions."""

from langchain_core.tools import tool

from src.models import loader, metadata as meta_module
from src.xai.counterfactual import CounterfactualExplainer


@tool
def explain_how_to_be_that(instance: dict, target_label: str) -> dict:
    """Suggest how the input could be changed to obtain a target label.

    Uses counterfactual generation (DiCE if training data available,
    synthetic perturbation fallback otherwise) to show what feature
    changes would make the model predict the target label.

    Args:
        instance: Feature name -> value dict.
            Example: {"glucose": 148, "bmi": 33.6, "age": 50}
        target_label: Desired predicted label.
            Example: "positive", "setosa", "virginica"

    Returns:
        Dict with keys: original_prediction, target_label,
        counterfactuals (list of feature change sets), method,
        data_source, warning.
    """
    record = loader.get_active()
    if record is None:
        return {"error": "No model loaded. Please upload a .pkl classifier first."}
    if record.modality != "tabular":
        return {
            "error": (
                "Counterfactual generation is currently only supported for "
                "tabular models."
            )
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

    explainer = CounterfactualExplainer()
    return explainer.explain(
        record.model,
        instance,
        target_class=target_label,
        training_data=training_data,
        feature_names=feature_names,
    )


__all__ = ["explain_how_to_be_that"]
