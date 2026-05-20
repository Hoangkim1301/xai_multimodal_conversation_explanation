from langchain_core.messages import SystemMessage
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from src.agent.state import AgentState
from src.config.prompts import SYSTEM_PROMPT
from src.config.settings import settings


def _create_llm():
    """Create the configured LLM client.

    Called at node invocation time (not at module load) so that a missing
    or unreachable LLM endpoint does not block LangGraph Server startup.
    """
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


def call_model(state: AgentState) -> dict:
    """Single LLM node: prepend system prompt and call the model.

    Returns a dict with the assistant response appended to `messages`.
    MessagesState's reducer merges this list into the existing history.
    """
    llm = _create_llm()
    messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
    response = llm.invoke(messages)
    return {"messages": [response]}


# --- Graph definition ---

builder = StateGraph(AgentState)
builder.add_node("agent", call_model)
builder.add_edge(START, "agent")
builder.add_edge("agent", END)

# LangGraph Server manages the checkpointer automatically.
# Do NOT pass checkpointer= here when using `langgraph dev`.
graph = builder.compile()
