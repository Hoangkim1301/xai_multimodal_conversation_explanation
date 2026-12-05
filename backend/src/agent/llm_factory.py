"""Shared LLM factory for agent nodes and auxiliary tools."""

from langchain_ollama import ChatOllama

from src.agent.llm.openai_chat import ReasoningChatOpenAI
from src.config.runtime_config import client_api_key, llm_config

_OPENAI_COMPATIBLE_PROVIDERS = {"openai", "openai-compatible", "openai_compatible"}


def create_llm(*, reasoning: bool = True, timeout_s: float | None = None, **kwargs):
    """Create the configured LLM client; reasoning is kept as content blocks.

    With ``reasoning=False`` the model is asked to think as little as possible: Ollama gets
    ``reasoning=False``, OpenAI-compatible servers get the lowest ``reasoning_effort``.

    ``timeout_s`` bounds each HTTP request of this client (the OpenAI ``timeout``, or the httpx
    timeout of the Ollama client). ``None`` keeps the client default, which is no bound on
    Ollama; chat streaming does not pass it. Non-streaming callers (the RAG VLM parser, the RAG
    LLM reranker) pass one.
    """
    config = llm_config()
    provider = config.provider.lower().strip()

    model_name = kwargs.pop("model", None) or config.agent_model
    base_url = kwargs.pop("base_url", None) or config.base_url

    if provider in _OPENAI_COMPATIBLE_PROVIDERS:
        if not reasoning:
            kwargs.setdefault("reasoning_effort", "low")
        if timeout_s is not None:
            kwargs["timeout"] = timeout_s
        return ReasoningChatOpenAI(
            model=model_name,
            base_url=base_url,
            api_key=client_api_key(config),
            **kwargs,
        )

    client_kwargs = kwargs.pop("client_kwargs", {})
    if timeout_s is not None:
        client_kwargs = {**client_kwargs, "timeout": timeout_s}
    if config.api_key:
        client_kwargs = {
            **client_kwargs,
            "headers": {
                **client_kwargs.get("headers", {}),
                "Authorization": f"Bearer {config.api_key}",
            },
        }

    return ChatOllama(
        model=model_name,
        base_url=base_url,
        client_kwargs=client_kwargs,
        **{"reasoning": reasoning, "output_version": "v1", **kwargs},
    )
