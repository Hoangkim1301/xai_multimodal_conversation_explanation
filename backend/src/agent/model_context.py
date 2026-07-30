"""Resolve the model selected for one tool call."""

from src.models import loader


def resolve_model(model_id: str | None = None):
    """Return the explicitly selected model or the manual active-model fallback."""
    if model_id:
        return loader.get_by_id(model_id)
    return loader.get_active()


def model_error(model_id: str | None = None) -> str:
    """Return a stable user-facing error for an unavailable model."""
    if model_id:
        return f"Model '{model_id}' is not registered. Please choose an uploaded model."
    return "No model loaded. Please upload a .pkl classifier first."
