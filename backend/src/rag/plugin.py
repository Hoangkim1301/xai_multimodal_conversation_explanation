"""Document RAG plugin entry (``PLUGIN``). The agent registry imports this only when RAG_ENABLED.

Imports here stay light: the search body imports ``src.rag.service`` (and through it the
Postgres and embedding libraries) only when a search runs.
"""

import concurrent.futures
import contextvars
from typing import Annotated, Any

from langchain_core.tools import InjectedToolArg, tool

from src.agent.plugins import Plugin, PluginUnavailable
from src.config.settings import settings
from src.rag import availability
from src.rag.api import router as rag_router
from src.rag.history import summarise_stale_search_results

_SEARCH_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="rag-search")


@tool(parse_docstring=True, response_format="content_and_artifact")
def search_documents(
    query: str,
    # Injected by XAIToolGuard from the turn's selected model, so the model cannot pick the scope.
    model_id: Annotated[str | None, InjectedToolArg] = None,
) -> tuple[str, Any]:
    """Search the uploaded documents (papers, method descriptions, notes) for passages.

    Use when the user asks what a document says, or asks for a source or citation.
    Cite the passages you use by their [number] and file name. Do not present document
    text as the model's own prediction.

    Args:
        query: The question or the keywords to search for.
    """
    from src.rag.service import search_passages

    timeout = settings.rag_tool_timeout_s
    # A copied context carries the caller's Langfuse trace into the worker thread.
    context = contextvars.copy_context()
    future = _SEARCH_POOL.submit(context.run, search_passages, query, model_id)
    try:
        return future.result(timeout=timeout)
    except concurrent.futures.TimeoutError:
        return f"ERROR: document search timed out after {timeout:g} seconds.", None
    except Exception as exc:  # the agent relays the message; a failed search never ends a turn
        return f"ERROR: document search failed: {exc}", None


def _startup_check() -> None:
    """Register the tool only when the store answers; otherwise the agent runs without it.

    Once the store answers, the runtime is built in the background (``warm_in_background``),
    so the first search does not pay the cold open inside RAG_TOOL_TIMEOUT_S.
    """
    from src.rag.service import RagUnavailable, probe, warm_in_background

    try:
        probe()
    except RagUnavailable as exc:
        raise PluginUnavailable(str(exc)) from exc
    warm_in_background()


PLUGIN = Plugin(
    name="rag",
    tools=[search_documents],
    skill=(
        "Documents: search_documents returns numbered passages from the uploaded papers and "
        "notes, with file names. Cite them; say when the documents do not cover a question."
    ),
    routes=rag_router,
    startup_check=_startup_check,
    active=availability.documents_indexed,
    history=summarise_stale_search_results,
)
