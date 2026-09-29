"""List uploaded documentation filenames for one selected model."""

from langchain_core.tools import tool

from src.agent.model_context import model_error, resolve_model
from src.models.knowledge_store import list_documents


@tool
def glob_model_knowledge(pattern: str = "*", model_id: str | None = None) -> dict:
    """List model documentation files matching a filename-only glob pattern.

    Use this to find an uploaded Markdown or text document before searching it.
    Patterns cannot contain directory paths. This tool only sees documents
    attached to the selected model; it does not choose a model.

    Args:
        pattern: Filename pattern such as "*", "*.md", or "guide*".
        model_id: ID of the model selected for this turn.
    """
    record = resolve_model(model_id)
    if record is None:
        return {"error": model_error(model_id)}
    try:
        documents = list_documents(record.model_id, pattern)
    except ValueError as exc:
        return {"error": str(exc)}
    except OSError:
        return {"error": "Could not list the model's knowledge documents."}
    return {"model_id": record.model_id, "documents": documents}


__all__ = ["glob_model_knowledge"]
