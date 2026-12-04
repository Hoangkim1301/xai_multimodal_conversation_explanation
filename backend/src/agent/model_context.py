"""Resolve the model selected for one tool call."""

from src.models import loader


def resolve_model(model_id: str | None = None):
    """Return the explicitly selected model or the manual active-model fallback."""
    if model_id:
        return loader.get_by_id(model_id)
    return loader.get_active()
