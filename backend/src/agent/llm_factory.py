"""Shared LLM factory for agent nodes and auxiliary tools."""

from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from src.config.runtime_config import client_api_key, llm_config

_OPENAI_COMPATIBLE_PROVIDERS = {"openai", "openai-compatible", "openai_compatible"}


def create_llm(**kwargs):
    """Create the configured LLM client."""
    config = llm_config()
    provider = config.provider.lower().strip()

    if provider in _OPENAI_COMPATIBLE_PROVIDERS:
        return ChatOpenAI(
            model=config.agent_model,
            base_url=config.base_url,
            api_key=client_api_key(config),
            **kwargs,
        )

    client_kwargs = kwargs.pop("client_kwargs", {})
    if config.api_key:
        client_kwargs = {
            **client_kwargs,
            "headers": {
                **client_kwargs.get("headers", {}),
                "Authorization": f"Bearer {config.api_key}",
            },
        }

    return ChatOllama(
        model=config.agent_model,
        base_url=config.base_url,
        client_kwargs=client_kwargs,
        **kwargs,
    )
