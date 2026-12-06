"""explain_how_to_still_be_this tool — stability search."""

from langchain_core.tools import tool

from src.agent.model_context import resolve_model
from src.agent.tools._common import load_training_frame, metadata_feature_names
from src.config.settings import settings
from src.models.loader import ModelRecord
from src.xai.counterfactual import CounterfactualExplainer


@tool(parse_docstring=True)
def explain_how_to_still_be_this(
    instance: dict, model_id: str | None = None, include_borderline: bool = True
) -> dict:
    """Identify changes that would preserve the current prediction.

    Use when the user asks which changes to an input would keep the same prediction.
    Supported for tabular and text models.

    For tabular models each feature is perturbed on its own, 200 random times, within a
    fractional range of its current value: `tolerance` is that range (0.3 means plus or
    minus 30 percent) and `flip_rate` is the share of those perturbations that changed
    the predicted label. A feature with flip_rate 0.0 never changed the label in the
    tested range; the result says nothing about values outside that range.

    Args:
        instance: The input to analyze. Tabular models take a mapping of feature name to value
            and text models take a mapping with the key "text" holding the string to classify.
            Image models are not supported by this tool.
        model_id: model_id from the model catalog; omit when only one model exists.
        include_borderline: For text models, also return same-label examples near the
            decision boundary. Defaults to true.
    """
    record = resolve_model(model_id)
    if record is None:
        return {"error": "No model loaded. Please upload a .pkl classifier first."}
    if record.modality == "text":
        return _how_to_still_text(record, instance, include_borderline)
    if record.modality != "tabular":
        return {"error": "Stability analysis is currently supported for tabular and text models."}

    feature_names = metadata_feature_names(record) or list(instance.keys())
    return CounterfactualExplainer().stability_search(
        record.model,
        instance,
        feature_names=feature_names,
        training_data=load_training_frame(record, feature_names),
    )


def _how_to_still_text(record: ModelRecord, instance: dict, include_borderline: bool) -> dict:
    from src.xai.text_counterfactual import PolyjuiceConfig
    from src.xai.text_stability import TextStabilityExplainer

    config = PolyjuiceConfig(
        model_path=settings.polyjuice_model_path,
        device=settings.polyjuice_device,
        local_files_only=settings.polyjuice_local_files_only,
    )
    return TextStabilityExplainer(config, settings.text_ner_model).explain(
        record.model,
        instance.get("text"),
        record.classes,
        include_borderline=include_borderline,
    )


__all__ = ["explain_how_to_still_be_this"]
