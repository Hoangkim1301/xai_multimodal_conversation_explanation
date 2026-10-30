"""explain_how_to_still_be_this tool — stability search."""

from langchain_core.tools import tool
from src.agent.model_context import resolve_model
from src.models import metadata as meta_module
from src.xai.counterfactual import CounterfactualExplainer


@tool
def explain_how_to_still_be_this(
    instance: dict, model_id: str | None = None, include_borderline: bool = True
) -> dict:
    """Identify changes that would preserve the current prediction.

    Text uses LIME-guided Polyjuice synonym substitutions on supporting words,
    verified by the uploaded classifier. Strong-confidence cases are primary;
    include_borderline optionally explores same-label cases near the boundary.
    Tabular data retains its independent feature perturbation search.

    Args:
        instance: Feature name -> value dict.
            Example: {"glucose": 148, "bmi": 33.6, "age": 50}
        include_borderline: Include optional text boundary examples (default True).

    Returns:
        Dict with keys: current_prediction, stable_features,
        sensitive_features.
    """
    record = resolve_model(model_id)
    if record is None:
        return {"error": "No model loaded. Please upload a .pkl classifier first."}
    if record.modality == "text":
        return _how_to_still_text(record, instance, include_borderline)
    if record.modality != "tabular":
        return {"error": ("Stability analysis is currently supported for tabular and text models.")}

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


def _how_to_still_text(record, instance: dict, include_borderline: bool = True) -> dict:
    from src.config.settings import settings
    from src.xai.text_counterfactual import PolyjuiceConfig
    from src.xai.text_stability import TextStabilityExplainer

    text = instance.get("text") if isinstance(instance, dict) else str(instance)
    config = PolyjuiceConfig(
        model_path=settings.polyjuice_model_path,
        device=settings.polyjuice_device,
        local_files_only=settings.polyjuice_local_files_only,
    )
    return TextStabilityExplainer(config, settings.text_ner_model).explain(
        record.model, text, record.classes, include_borderline=include_borderline
    )


__all__ = ["explain_how_to_still_be_this"]
