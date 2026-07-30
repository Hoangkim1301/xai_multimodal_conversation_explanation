"""get_model_information tool — reads from ModelMetadata and ModelRecord."""

from langchain_core.tools import tool

from src.models import loader, metadata as meta_module


@tool
def get_model_information() -> dict:
    """Describe the model, training setup, strengths, and limitations.

    Use this when the user asks about the model itself: what algorithm,
    how it was trained, what it is good or bad at.

    Returns:
        Dict with keys: name, algorithm, description, training_notes,
        n_classes, classes, framework, feature_count, model_id.
    """
    record = loader.get_active()

    model_type = getattr(record, "model_type", None)
    modality = getattr(record, "modality", None)
    is_classifier = model_type == "classifier"

    if record is None:
        return {"error": "No model loaded. Please upload a supported model first."}

    model_meta = meta_module.get(record.model_id)
    return {
        "name": model_meta.name if model_meta else "Unknown",
        "algorithm": model_meta.algorithm if model_meta else record.framework,
        "description": model_meta.description if model_meta else "",
        "training_notes": model_meta.training_notes if model_meta else "",
        "model_type": model_type,
        "modality": modality,
        "n_classes": record.n_classes if is_classifier else None,
        "classes": record.classes if is_classifier else None,
        "framework": record.framework,
        "feature_count": (
            len(model_meta.dataset.feature_specs)
            if model_meta
            and model_meta.dataset
            and model_meta.dataset.feature_specs
            else 0
        ),
        "model_id": record.model_id,
    }


__all__ = ["get_model_information"]
