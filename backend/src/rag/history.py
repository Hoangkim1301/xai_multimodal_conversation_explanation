"""Shortens older document-search results in the model's view of the conversation.

Each search returns its passages as the tool content, and the passages stay in the thread
history. Over several questions that grows the context without bound. The model view keeps only
the latest search result in full; every older one becomes a one-line stub that names the query
and the files it cited. The stored messages are not changed (``TurnContext`` applies this to a
copy of the messages for each model call).

The stub reads the structured ``artifact`` that ``search_documents`` attaches to its ToolMessage,
not the passage text, so a chunk whose text looks like a header cannot corrupt it.
"""

from __future__ import annotations

from langchain_core.messages import BaseMessage, ToolMessage

SEARCH_TOOL_NAME = "search_documents"
_MAX_QUERY_CHARS = 200


def summarise_stale_search_results(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Messages with every search result but the latest replaced by a stub."""
    searches = [
        index
        for index, message in enumerate(messages)
        if isinstance(message, ToolMessage) and _is_search_result(message)
    ]
    stale = set(searches[:-1])
    if not stale:
        return messages
    return [_stub(message) if index in stale else message for index, message in enumerate(messages)]


def stub_text(artifact: dict) -> str:
    """One line that says what an earlier search asked and which files it cited."""
    query = str(artifact.get("query", ""))[:_MAX_QUERY_CHARS]
    passages = artifact.get("passages") or []
    if passages:
        cited = ", ".join(f"[{p['number']}] {p['source']}" for p in passages)
        found = f"passages {cited}"
    else:
        found = "no passages matched"
    return f'[earlier document search for "{query}": {found}]'


def _is_search_result(message: ToolMessage) -> bool:
    return message.name == SEARCH_TOOL_NAME and isinstance(message.artifact, dict)


def _stub(message: ToolMessage) -> ToolMessage:
    return message.model_copy(update={"content": stub_text(message.artifact)})
