import json
from collections.abc import AsyncIterator

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from src.api.schemas import ChatRequest, ChatResponse, ChatMessage
from src.config.settings import settings
from src.config.prompts import SYSTEM_PROMPT

router = APIRouter()


def _create_llm():
    """Create the configured LLM client."""
    provider = settings.llm_provider.lower().strip()

    if provider in {"openai", "openai-compatible", "openai_compatible"}:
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


def _build_messages(history: list[ChatMessage], user_message: str):
    """Convert chat history + new message into LangChain message objects."""
    messages = [SystemMessage(content=SYSTEM_PROMPT)]
    for msg in history:
        if msg.role == "user":
            messages.append(HumanMessage(content=msg.content))
        elif msg.role == "assistant":
            messages.append(AIMessage(content=msg.content))
    messages.append(HumanMessage(content=user_message))
    return messages


def _serialize_history(history: list[ChatMessage]) -> list[dict[str, str]]:
    """Convert chat history into JSON-serializable payloads."""
    return [message.model_dump() for message in history]


def _extract_chunk_text(chunk) -> str:
    """Extract text content from LangChain streaming chunks."""
    content = getattr(chunk, "content", "")

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text", "")))
            else:
                parts.append(str(item))
        return "".join(parts)

    if content is None:
        return ""

    return str(content)


def _format_sse_event(event: str, payload: dict[str, object]) -> str:
    """Format a server-sent event payload."""
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


async def _stream_chat_response(request: ChatRequest) -> AsyncIterator[str]:
    """Stream assistant tokens as SSE events."""
    try:
        llm = _create_llm()
    except ValueError as e:
        yield _format_sse_event("error", {"detail": str(e)})
        return

    messages = _build_messages(request.history, request.message)
    assistant_parts: list[str] = []

    try:
        async for chunk in llm.astream(messages):
            chunk_text = _extract_chunk_text(chunk)
            if not chunk_text:
                continue

            assistant_parts.append(chunk_text)
            yield _format_sse_event("chunk", {"delta": chunk_text})
    except Exception as e:
        yield _format_sse_event("error", {"detail": f"LLM service unavailable: {str(e)}"})
        return

    assistant_content = "".join(assistant_parts)
    updated_history = list(request.history)
    updated_history.append(ChatMessage(role="user", content=request.message))
    updated_history.append(ChatMessage(role="assistant", content=assistant_content))

    yield _format_sse_event(
        "done",
        {
            "response": assistant_content,
            "history": _serialize_history(updated_history),
        },
    )


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Main conversational endpoint. Sends message to LLM and returns response."""
    try:
        llm = _create_llm()
        messages = _build_messages(request.history, request.message)
        response = await llm.ainvoke(messages)
        assistant_content = response.content

        # Build updated history
        updated_history = list(request.history)
        updated_history.append(ChatMessage(role="user", content=request.message))
        updated_history.append(ChatMessage(role="assistant", content=assistant_content))

        return ChatResponse(response=assistant_content, history=updated_history)

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e),
        )

    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail=f"LLM service unavailable: {str(e)}",
        )


@router.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """Streaming conversational endpoint that emits SSE chunks."""
    return StreamingResponse(
        _stream_chat_response(request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
