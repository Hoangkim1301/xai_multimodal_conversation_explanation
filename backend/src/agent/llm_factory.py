"""Shared LLM factory for agent nodes and auxiliary tools."""

from src.agent.llm.openai_chat import ReasoningChatOpenAI
from src.config.runtime_config import client_api_key, llm_config


def create_llm(*, reasoning: bool = True, **kwargs):
    """Create the configured OpenAI-compatible LLM client; reasoning is kept as content blocks.

    With ``reasoning=False`` the model is asked to think as little as possible by sending the
    lowest ``reasoning_effort``.
    """
    config = llm_config()
    model_name = kwargs.pop("model", None) or config.agent_model
    if not reasoning:
        kwargs.setdefault("reasoning_effort", "low")
    return ReasoningChatOpenAI(
        model=model_name,
        base_url=config.base_url,
        api_key=client_api_key(config),
        **kwargs,
    )
