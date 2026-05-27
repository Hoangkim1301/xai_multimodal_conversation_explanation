from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from openai import OpenAI

from src.agent.message_utils import (
    build_ai_message_from_openai_payload,
    message_content_to_text,
    normalize_ai_message_content,
)
from src.agent.state import AgentState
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


def _serialize_message_for_openai(message: BaseMessage) -> dict[str, str] | None:
    role_map = {
        "system": "system",
        "human": "user",
        "ai": "assistant",
    }
    role = role_map.get(message.type)
    if role is None:
        return None

    return {
        "role": role,
        "content": message_content_to_text(message.content),
    }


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
    response = client.chat.completions.create(
        model=settings.agent_model,
        messages=serialized_messages,
    )
    return build_ai_message_from_openai_payload(response.choices[0].message.model_dump())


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
        llm = _create_llm()
        response = llm.invoke(messages)

    response = normalize_ai_message_content(response)
    return {"messages": [response]}


# --- Graph definition ---

builder = StateGraph(AgentState)
builder.add_node("agent", call_model)
builder.add_edge(START, "agent")
builder.add_edge("agent", END)

# LangGraph Server manages the checkpointer automatically.
# Do NOT pass checkpointer= here when using `langgraph dev`.
graph = builder.compile()
