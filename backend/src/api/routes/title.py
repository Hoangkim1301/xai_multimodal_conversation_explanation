"""POST /title — generate a short conversation title from messages.

Called by the frontend's `generateTitle` adapter after the first exchange.
No LangGraph graph node needed — a standalone FastAPI endpoint.
"""

from fastapi import APIRouter
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from src.agent.llm_factory import create_llm
from src.agent.message_utils import message_content_to_text

router = APIRouter()

_TITLE_PROMPT = (
    "You are generating a short conversation title. "
    "The title must be minimal (2-6 words), readable, and convey the context of the conversation. "
    "Given the user's first message below, return only the title text — no quotes, no punctuation, no explanation."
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
        llm = create_llm(reasoning=False)
        reply = llm.invoke(
            [
                SystemMessage(content=_TITLE_PROMPT),
                HumanMessage(content=user_text),
            ]
        ).content
        title = message_content_to_text(reply).strip()
        if title:
            return TitleResponse(title=title)
    except Exception:  # noqa: S110 — title generation is best-effort; fall back to user text.
        pass
    return TitleResponse(title=user_text[:50])
