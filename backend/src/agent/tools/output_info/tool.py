"""get_output_information tool — reads from ModelMetadata and ModelRecord."""

from langchain_core.tools import tool

from src.agent.model_context import resolve_model
from src.models import metadata as meta_module


@tool(parse_docstring=True)
def get_output_information(model_id: str | None = None) -> dict:
    """Explain the meaning of the model outputs.

    Use when the user asks what the output means: what the classes are or what a
    probability represents.

    Args:
        model_id: model_id from the model catalog; omit when only one model exists.
    """
    record = resolve_model(model_id)
    if record is None:
        return {"error": "No model loaded. Please upload a .pkl classifier first."}

    model_meta = meta_module.get(record.model_id)
    ds = model_meta.dataset if model_meta else None

    return {
        "model_type": record.model_type,
        "classes": record.classes,
        "output_description": (ds.target_description if ds else "Model output classes"),
        "has_probabilities": hasattr(record.model, "predict_proba"),
    }


__all__ = ["get_output_information"]
