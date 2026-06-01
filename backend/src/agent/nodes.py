import json

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from openai import OpenAI
from langchain_core.runnables import RunnableConfig
from langgraph.types import StreamWriter

from src.agent.message_utils import (
    build_ai_message_from_openai_payload,
    message_content_to_text,
    normalize_ai_message_content,
)
from src.agent.state import AgentState
from src.agent.tools.registry import TOOLS, bind_tools
from src.agent.title import generate_conversation_title
from src.config.prompts import SYSTEM_PROMPT
from src.config.settings import settings


_OPENAI_COMPATIBLE_PROVIDERS = {"openai", "openai-compatible", "openai_compatible"}


def _create_llm():
    """Create the configured LLM client.

    Called at node invocation time (not at module load) so that a missing
    or unreachable LLM endpoint does not block LangGraph Server startup.
    """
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


def _serialize_message_for_openai(message: BaseMessage) -> dict | None:
    # Tool result messages must be forwarded so the model can read the tool output.
    if isinstance(message, ToolMessage):
        return {
            "role": "tool",
            "content": str(message.content),
            "tool_call_id": message.tool_call_id,
        }

    role_map = {
        "system": "system",
        "human": "user",
        "ai": "assistant",
    }
    role = role_map.get(message.type)
    if role is None:
        return None

    serialized: dict = {
        "role": role,
        "content": message_content_to_text(message.content),
    }
    # Include tool_calls so the API can match this turn to the following ToolMessage.
    if hasattr(message, "tool_calls") and message.tool_calls:
        serialized["tool_calls"] = [
            {
                "id": tc["id"],
                "type": "function",
                "function": {
                    "name": tc["name"],
                    "arguments": json.dumps(tc["args"]),
                },
            }
            for tc in message.tool_calls
        ]
    return serialized


def _invoke_openai_compatible(messages: list[BaseMessage]) -> AIMessage:
    if not settings.llm_api_key:
        raise ValueError("LLM_API_KEY is required when LLM_PROVIDER is openai-compatible")

    client = OpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
    )
    serialized_messages = [
        payload
        for message in messages
        if (payload := _serialize_message_for_openai(message)) is not None
    ]
    openai_tools = [convert_to_openai_tool(t) for t in TOOLS]
    response = client.chat.completions.create(
        model=settings.agent_model,
        messages=serialized_messages,
        tools=openai_tools,
        tool_choice="auto",
    )
    choice_message = response.choices[0].message

    # Build AIMessage — reasoning extraction is handled by build_ai_message_from_openai_payload
    # (preserves <think> blocks / reasoning fields from providers like DeepSeek-R1)
    ai_msg = build_ai_message_from_openai_payload(choice_message.model_dump())

    # Attach tool calls to the AIMessage so LangGraph's tools_condition can route correctly
    raw_tool_calls = choice_message.tool_calls or []
    if raw_tool_calls:
        tool_calls = [
            {
                "id": tc.id,
                "name": tc.function.name,
                "args": json.loads(tc.function.arguments),
                "type": "tool_call",
            }
            for tc in raw_tool_calls
        ]
        return ai_msg.model_copy(update={"tool_calls": tool_calls})

    return ai_msg


def call_model(state: AgentState) -> dict:
    """Single LLM node: prepend system prompt and call the model.

    Returns a dict with the assistant response appended to `messages`.
    MessagesState's reducer merges this list into the existing history.
    """
    messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
    provider = settings.llm_provider.lower().strip()

    if provider in _OPENAI_COMPATIBLE_PROVIDERS:
        response = _invoke_openai_compatible(messages)
    else:
        llm = bind_tools(_create_llm())
        response = llm.invoke(messages)

    # Tool-calling turns: strip any <think> content to plain text rather than
    # converting to Anthropic-style structured blocks. Structured blocks confuse
    # Ollama/OpenAI serializers when the message is replayed as conversation history,
    # causing the model to lose awareness of its own prior tool call and loop forever.
    # Thinking blocks are only structured on the final (non-tool-call) response,
    # where they are safe to display in the UI.
    if response.tool_calls:
        clean_content = message_content_to_text(response.content) if response.content else ""
        response = response.model_copy(update={"content": clean_content})
    else:
        response = normalize_ai_message_content(response)
    return {"messages": [response]}


def _has_title_in_config(config: RunnableConfig) -> bool:
    """Check if thread already has a title in its metadata."""
    metadata = config.get("configurable", {}).get("metadata", {})
    if isinstance(metadata, str):
        import json as _json

        try:
            metadata = _json.loads(metadata)
        except (ValueError, TypeError):
            pass
    return isinstance(metadata, dict) and bool(metadata.get("title"))


def _is_first_exchange(messages: list) -> bool:
    """True when the conversation contains only the first user message plus
    the assistant's first response (and any tool calls/responses from that
    first turn)."""
    human_count = 0
    for m in messages:
        if isinstance(m, AIMessage) or isinstance(m, ToolMessage):
            continue
        if not isinstance(m, SystemMessage):
            human_count += 1
    return human_count == 1


def generate_conversation_title(
    state: AgentState, config: RunnableConfig, writer: StreamWriter
) -> dict:
    """Generate a conversation title on the first exchange.

    Returns an empty dict — the title is emitted via writer, not written to
    graph state.
    """
    if _has_title_in_config(config):
        return {}
    if not _is_first_exchange(state["messages"]):
        return {}
    title = generate_conversation_title(state["messages"])
    if title:
        writer({"ns": "thread_title", "data": {"title": title}})
    return {}
