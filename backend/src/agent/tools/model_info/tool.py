"""get_model_information tool — reads from ModelMetadata and ModelRecord."""

from langchain_core.tools import tool

from src.agent.model_context import resolve_model
from src.models import metadata as meta_module

# Keep large model cards out of the chat context. The UI links to the complete file.
_MODEL_CARD_LIMIT = 8000


@tool(parse_docstring=True)
def get_model_information(model_id: str | None = None) -> dict:
    """Describe the model, training setup, strengths, and limitations.

    Use when the user asks about the model itself: which algorithm, how it was
    trained, what it is good or bad at.

    Args:
        model_id: model_id from the model catalog; omit when only one model exists.
    """
    record = resolve_model(model_id)
    if record is None:
        return {"error": "No model loaded. Please upload a .pkl classifier first."}

    model_meta = meta_module.get(record.model_id)
    specs = model_meta.dataset.feature_specs if model_meta else []
    result = {
        "name": model_meta.name if model_meta else "Unknown",
        "algorithm": model_meta.algorithm if model_meta else record.framework,
        "description": model_meta.description if model_meta else "",
        "dataset_name": model_meta.dataset.name if model_meta else "",
        "training_notes": model_meta.training_notes if model_meta else "",
        "n_classes": record.n_classes,
        "classes": record.classes,
        "framework": record.framework,
        "feature_count": len(specs),
        "features": [{"name": f.name, "dtype": f.dtype} for f in specs],
        "model_id": record.model_id,
    }
    card = model_meta.model_card if model_meta else None
    if card:
        result["model_card"] = card[:_MODEL_CARD_LIMIT]
        result["model_card_truncated"] = len(card) > _MODEL_CARD_LIMIT
    return result


__all__ = ["get_model_information"]
