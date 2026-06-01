"""Conversation title generation.

Generates a short 2-6 word title from the user's first message.
Uses the same LLM configured for the agent — no separate model needed.
"""

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from src.config.settings import settings

_TITLE_PROMPT = (
    "You are generating a short conversation title. "
    "The title must be minimal (2-6 words), readable, and convey the context of the conversation. "
    "Given the user's first message below, return only the title text — no quotes, no punctuation, no explanation."
)

_OPENAI_COMPATIBLE_PROVIDERS = {"openai", "openai-compatible", "openai_compatible"}


def _create_llm():
    """Create the same LLM configured for the agent."""
    provider = settings.llm_provider.lower().strip()

    if provider in _OPENAI_COMPATIBLE_PROVIDERS:
        if not settings.llm_api_key:
            raise ValueError("LLM_API_KEY is required when LLM_PROVIDER is openai-compatible")

        return ChatOpenAI(
            model=settings.agent_model,
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
        )

    return ChatOllama(
        model=settings.agent_model,
        base_url=settings.llm_base_url,
    )


def generate_conversation_title(messages: list) -> str | None:
    """Generate a short title from the user's first message.

    Args:
        messages: Conversation messages (from state["messages"]).

    Returns:
        A short title string, or None if generation fails.
    """
    # Find the first human message
    first_msg = None
    for m in messages:
        if isinstance(m, HumanMessage):
            first_msg = m
            break

    if first_msg is None:
        return None

    user_text = _extract_text(first_msg)
    if not user_text:
        return None

    try:
        llm = _create_llm()
        title = str(llm.invoke([
            SystemMessage(content=_TITLE_PROMPT),
            HumanMessage(content=user_text),
        ]).content).strip()
        if title:
            return title
    except Exception:
        pass
    return None


def _extract_text(message: HumanMessage) -> str:
    """Extract plain text from a HumanMessage."""
    content = message.content
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return " ".join(parts).strip()
    return str(content).strip()
