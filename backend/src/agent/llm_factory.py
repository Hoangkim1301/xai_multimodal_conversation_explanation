"""Shared LLM factory for agent nodes and auxiliary tools."""

from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from src.config.settings import settings


_OPENAI_COMPATIBLE_PROVIDERS = {"openai", "openai-compatible", "openai_compatible"}


def create_llm(**kwargs):
    """Create the configured LLM client."""
    provider = settings.llm_provider.lower().strip()

    if provider in _OPENAI_COMPATIBLE_PROVIDERS:
        if not settings.llm_api_key:
            raise ValueError(
                "LLM_API_KEY is required when LLM_PROVIDER is openai-compatible"
            )

        return ChatOpenAI(
            model=settings.agent_model,
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            **kwargs,
        )

    client_kwargs = kwargs.pop("client_kwargs", {})
    if settings.llm_api_key:
        client_kwargs = {
            **client_kwargs,
            "headers": {
                **client_kwargs.get("headers", {}),
                "Authorization": f"Bearer {settings.llm_api_key}",
            },
        }

    return ChatOllama(
        model=settings.agent_model,
        base_url=settings.llm_base_url,
        client_kwargs=client_kwargs,
        **kwargs,
    )
