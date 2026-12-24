"""Shared LLM factory for agent nodes and auxiliary tools."""

from src.agent.llm.openai_chat import ReasoningChatOpenAI
from src.config.runtime_config import client_api_key, llm_config


def create_llm(
    *,
    reasoning: bool = True,
    effort_off: str = "low",
    timeout_s: float | None = None,
    **kwargs,
):
    """Create the configured OpenAI-compatible LLM client; reasoning is kept as content blocks.

    With ``reasoning=False`` the model is asked to think as little as possible by sending
    ``reasoning_effort=effort_off``. ``none`` switches thinking off, but only some models accept it.

    ``timeout_s`` bounds each HTTP request of this client (the OpenAI ``timeout``). ``None``
    keeps the client default; chat streaming does not pass it. Non-streaming callers (the RAG
    VLM parser, the RAG LLM reranker) pass one.
    """
    config = llm_config()
    model_name = kwargs.pop("model", None) or config.agent_model
    base_url = kwargs.pop("base_url", None) or config.base_url
    if not reasoning:
        kwargs.setdefault("reasoning_effort", effort_off)
    if timeout_s is not None:
        kwargs["timeout"] = timeout_s
    # ChatOpenAI asks a streaming server for token counts only on the official OpenAI URL. The
    # composer's context ring reads them from the message's usage_metadata.
    kwargs.setdefault("stream_usage", True)
    return ReasoningChatOpenAI(
        model=model_name,
        base_url=base_url,
        api_key=client_api_key(config),
        **kwargs,
    )
