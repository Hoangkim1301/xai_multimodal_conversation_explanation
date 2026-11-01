"""Shared LLM factory for agent nodes and auxiliary tools."""

from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from src.config.runtime_config import llm_config

_OPENAI_COMPATIBLE_PROVIDERS = {"openai", "openai-compatible", "openai_compatible"}


def create_llm(**kwargs):
    """Create the configured LLM client."""
    provider = llm_config().provider.lower().strip()

    if provider in _OPENAI_COMPATIBLE_PROVIDERS:
        if not llm_config().api_key:
            raise ValueError("LLM_API_KEY is required when LLM_PROVIDER is openai-compatible")

        return ChatOpenAI(
            model=llm_config().agent_model,
            base_url=llm_config().base_url,
            api_key=llm_config().api_key,
            **kwargs,
        )

    client_kwargs = kwargs.pop("client_kwargs", {})
    if llm_config().api_key:
        client_kwargs = {
            **client_kwargs,
            "headers": {
                **client_kwargs.get("headers", {}),
                "Authorization": f"Bearer {llm_config().api_key}",
            },
        }

    return ChatOllama(
        model=llm_config().agent_model,
        base_url=llm_config().base_url,
        client_kwargs=client_kwargs,
        **kwargs,
    )
