"""explain_how_to_be_that tool — counterfactual suggestions."""

from langchain_core.tools import tool
from src.agent.model_context import resolve_model
from src.models import metadata as meta_module
from src.xai.counterfactual import CounterfactualExplainer


@tool(parse_docstring=True)
def explain_how_to_be_that(instance: dict, target_label: str, model_id: str | None = None) -> dict:
    """Suggest verified changes that make the model predict a target label.

    Use when the user asks how an input would have to change to get a different
    prediction. Supported for tabular and text models.

    Args:
        instance: The input to analyze. Tabular models take a mapping of feature name to value
            and text models take a mapping with the key "text" holding the string to classify.
            Image models are not supported by this tool.
        target_label: The label the user wants predicted (use a class label from the model catalog).
        model_id: model_id from the model catalog; omit when only one model exists.
    """
    record = resolve_model(model_id)
    if record is None:
        return {"error": "No model loaded. Please upload a .pkl classifier first."}

    if record.modality == "text":
        return _how_to_be_text(record, instance, target_label)
    if record.modality != "tabular":
        return {
            "error": (
                "Counterfactual generation is currently supported for tabular and text models."
            )
        }

    model_meta = meta_module.get(record.model_id)
    feature_names = (
        [feature.name for feature in model_meta.dataset.feature_specs]
        if model_meta and model_meta.dataset.feature_specs
        else list(instance.keys())
    )

    training_data = None
    if record.training_data_path:
        import pandas as pd

        try:
            frame = pd.read_csv(record.training_data_path)
            training_data = frame[feature_names].values if feature_names else frame.values
        except Exception:
            training_data = None

    return CounterfactualExplainer().explain(
        record.model,
        instance,
        target_class=target_label,
        training_data=training_data,
        feature_names=feature_names,
    )


def _how_to_be_text(record, instance: dict, target_label: str) -> dict:
    """Explain original-label terms and return classifier-verified rewrites."""
    from src.config.settings import settings
    from src.xai.text_counterfactual import PolyjuiceConfig, TextCounterfactualExplainer

    text = instance.get("text") if isinstance(instance, dict) else str(instance)
    config = PolyjuiceConfig(
        model_path=settings.polyjuice_model_path,
        device=settings.polyjuice_device,
        local_files_only=settings.polyjuice_local_files_only,
    )
    result = TextCounterfactualExplainer(
        config=config,
        ner_model=settings.text_ner_model,
    ).explain(record.model, text, target_label, record.classes)
    # The shared counterfactual renderer enumerates tabular feature_changes.
    # Text edits live in replacements; do not fabricate numeric differences.
    for candidate in result.get("counterfactuals", []):
        candidate.setdefault("feature_changes", {})
    return result


__all__ = ["explain_how_to_be_that"]
