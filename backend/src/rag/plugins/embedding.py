"""Embedder for document RAG: an OpenAI-compatible ``/embeddings`` route (bge-m3 by default).

The endpoint defaults to the agent's LLM endpoint and key (``llm_config()``), so one server
can serve both. ``RAG_EMBED_BASE_URL`` and ``RAG_EMBED_MODEL`` override them. An empty
``RAG_EMBED_MODEL`` means no embedder: keyword search only, and no ingest.
"""

from functools import lru_cache

from langchain_openai import OpenAIEmbeddings

from src.config.runtime_config import client_api_key, llm_config
from src.config.settings import settings


@lru_cache(maxsize=1)
def _client(model: str, base_url: str, api_key: str) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=model,
        base_url=base_url,
        api_key=api_key,
        # The endpoint takes raw strings; LangChain's token-length check would need tiktoken.
        check_embedding_ctx_length=False,
    )


class LlmEndpointEmbedder:
    """Embeds with the LLM connection in use at the time of each call.

    The RAG runtime is built once, at startup, when a new install has no connection yet: the user
    enters it later in the Settings window.
    """

    def __init__(self, model: str) -> None:
        self.model = model

    def _current(self) -> OpenAIEmbeddings:
        config = llm_config()
        base_url = settings.rag_embed_base_url.strip() or config.base_url
        return _client(self.model, base_url, client_api_key(config))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._current().embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._current().embed_query(text)


def build_embedder() -> LlmEndpointEmbedder | None:
    """The embedder, or ``None`` when ``RAG_EMBED_MODEL`` is empty."""
    model = settings.rag_embed_model.strip()
    return LlmEndpointEmbedder(model) if model else None
