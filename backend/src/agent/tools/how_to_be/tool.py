"""explain_how_to_be_that tool — counterfactual suggestions."""

from langchain_core.tools import tool

from src.agent.model_context import resolve_model
from src.agent.tools._common import load_training_frame, metadata_feature_names
from src.config.settings import settings
from src.models.loader import ModelRecord
from src.xai.counterfactual import CounterfactualExplainer


@tool(parse_docstring=True)
def explain_how_to_be_that(instance: dict, target_label: str, model_id: str | None = None) -> dict:
    """Suggest verified changes that make the model predict a target label.

    Use when the user asks how an input would have to change to get a different
    prediction. Supported for tabular, text, and image models.

    Args:
        instance: The input to analyze. Tabular models take a mapping of feature name to value,
            text models take a mapping with the key "text" holding the string to classify,
            and image models take {} because the chat attachment supplies the image.
        target_label: The label the user wants predicted (use a class label from the model catalog).
        model_id: model_id from the model catalog; omit when only one model exists.
    """
    record = resolve_model(model_id)
    if record is None:
        return {"error": "No model loaded. Please upload a .pkl classifier first."}

    if record.modality == "image":
        return _how_to_be_image(record, instance, target_label)
    if record.modality == "text":
        return _how_to_be_text(record, instance, target_label)
    if record.modality != "tabular":
        return {
            "error": (
                "Counterfactual generation is currently supported for tabular, "
                "text, and image models."
            )
        }

    feature_names = metadata_feature_names(record) or list(instance.keys())
    frame = load_training_frame(record, feature_names)
    return CounterfactualExplainer().explain(
        record.model,
        instance,
        target_class=target_label,
        training_data=None if frame is None else frame.values,
        feature_names=feature_names,
    )


def _how_to_be_text(record: ModelRecord, instance: dict, target_label: str) -> dict:
    """Explain original-label terms and return classifier-verified rewrites."""
    from src.xai.text_counterfactual import PolyjuiceConfig, TextCounterfactualExplainer

    config = PolyjuiceConfig(
        model_path=settings.polyjuice_model_path,
        device=settings.polyjuice_device,
        local_files_only=settings.polyjuice_local_files_only,
    )
    result = TextCounterfactualExplainer(
        config=config,
        ner_model=settings.text_ner_model,
    ).explain(record.model, instance.get("text"), target_label, record.classes)
    # The shared counterfactual renderer enumerates tabular feature_changes.
    # Text edits live in replacements; do not fabricate numeric differences.
    for candidate in result.get("counterfactuals", []):
        candidate.setdefault("feature_changes", {})
    return result


def _how_to_be_image(record: ModelRecord, instance: dict, target_label: str) -> dict:
    """Generate V-CECE conceptual and visual counterfactuals for an attached image."""
    from src.models.instance_store import load_image, load_tensor_with_info
    from src.xai.vcece import VCECEConfig, VCECEExplainer

    instance_id = instance.get("instance_id")
    if not instance_id:
        return {"error": "Attach an image in this chat before requesting a counterfactual."}

    try:
        loaded = load_tensor_with_info(instance_id, preprocessing=record.preprocessing)
    except Exception as exc:
        return {"error": f"Image preprocessing failed: {exc}"}
    if loaded is None:
        return {"error": f"Instance '{instance_id}' not found or is not an image."}

    tensor, transform_info = loaded
    original_image = load_image(instance_id, color_mode="rgb")
    variant = str(instance.get("variant") or settings.vcece_variant or "v_cece_vlm")
    ordering = str(instance.get("ordering") or settings.vcece_ordering or "global_local")
    config = VCECEConfig(
        variant=variant,
        ordering=ordering,
        vlm_model=settings.vcece_vlm_model,
        webui_url=settings.vcece_webui_url,
        diffusion_model=settings.vcece_diffusion_model,
        grounding_dino_model=settings.vcece_grounding_dino_model,
        sam_model=settings.vcece_sam_model,
        device=settings.vcece_device,
        local_files_only=settings.vcece_local_files_only,
        reference_dataset_path=settings.vcece_reference_dataset_path
        or str(record.training_data_path or ""),
        max_steps=settings.vcece_max_steps,
    )
    # variant and ordering may come from the LLM; any failure must reach it as an error result.
    try:
        return VCECEExplainer(config=config).explain(
            record.model,
            tensor,
            target_label=target_label,
            class_labels=record.classes,
            original_image=original_image,
            preprocessing=record.preprocessing,
            transform_info=transform_info.to_dict(),
            source_concepts=instance.get("source_concepts"),
            target_concepts=instance.get("target_concepts"),
            reference_dataset=instance.get("reference_dataset"),
        )
    except Exception as exc:
        return {
            "error": f"Image counterfactual generation failed: {exc}",
            "modality": "image",
            "method": variant,
        }


__all__ = ["explain_how_to_be_that"]
