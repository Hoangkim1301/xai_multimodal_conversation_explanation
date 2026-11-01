"""POST /title — generate a short conversation title from messages.

Called by the frontend's `generateTitle` adapter after the first exchange.
No LangGraph graph node needed — a standalone FastAPI endpoint.
"""

from fastapi import APIRouter
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from src.config.runtime_config import llm_config

router = APIRouter()

_TITLE_PROMPT = (
    "You are generating a short conversation title. "
    "The title must be minimal (2-6 words), readable, and convey the context of the conversation. "
    "Given the user's first message below, return only the title text — no quotes, no punctuation, no explanation."
)

_OPENAI_COMPATIBLE_PROVIDERS = {"openai", "openai-compatible", "openai_compatible"}


def _create_llm():
    provider = llm_config().provider.lower().strip()
    if provider in _OPENAI_COMPATIBLE_PROVIDERS:
        if not llm_config().api_key:
            raise ValueError("LLM_API_KEY is required when LLM_PROVIDER is openai-compatible")
        return ChatOpenAI(
            model=llm_config().agent_model,
            base_url=llm_config().base_url,
            api_key=llm_config().api_key,
        )
    client_kwargs = {}
    if llm_config().api_key:
        client_kwargs["headers"] = {"Authorization": f"Bearer {llm_config().api_key}"}
    return ChatOllama(
        model=llm_config().agent_model,
        base_url=llm_config().base_url,
        client_kwargs=client_kwargs,
    )


class TitleRequest(BaseModel):
    messages: list[dict]


class TitleResponse(BaseModel):
    title: str


def _extract_text(message: dict) -> str:
    content = message.get("content", "")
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


def _find_first_user_text(messages: list[dict]) -> str | None:
    for m in messages:
        role = m.get("role") or m.get("type")
        if role == "human" or role == "user":
            return _extract_text(m)
    return None


@router.post("/title")
async def generate_title(req: TitleRequest) -> TitleResponse:
    """Generate a short title from the user's first message."""
    user_text = _find_first_user_text(req.messages)
    if not user_text:
        return TitleResponse(title="New conversation")

    try:
        llm = _create_llm()
        title = str(
            llm.invoke(
                [
                    SystemMessage(content=_TITLE_PROMPT),
                    HumanMessage(content=user_text),
                ]
            ).content
        ).strip()
        if title:
            return TitleResponse(title=title)
    except Exception:  # noqa: S110 — title generation is best-effort; fall back to user text.
        pass
    return TitleResponse(title=user_text[:50])
