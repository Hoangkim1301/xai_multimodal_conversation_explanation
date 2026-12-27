"""Embedder for document RAG: an OpenAI-compatible ``/embeddings`` route (bge-m3 by default).

``embedding_config()`` says which server and model: the chat server, another one, or none. It
comes from the Settings window, else from ``RAG_EMBED_MODEL`` and ``RAG_EMBED_BASE_URL``.
Without a model there is no embedder: documents are stored and searched by keyword only.
"""

from functools import lru_cache

from langchain_openai import OpenAIEmbeddings

from src.config.runtime_config import client_api_key, embedding_config, llm_config


@lru_cache(maxsize=1)
def _client(model: str, base_url: str, api_key: str) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=model,
        base_url=base_url,
        api_key=api_key,
        # The endpoint takes raw strings; LangChain's token-length check would need tiktoken.
        check_embedding_ctx_length=False,
    )


def embedding_client(model: str, base_url: str, api_key: str | None, use_llm_key: bool):
    """A client for these settings. The chat server's key goes out only when ``use_llm_key``."""
    llm = llm_config()
    key = client_api_key(llm) if use_llm_key else (api_key or "not-needed")
    return _client(model, base_url or llm.base_url, key)


class LlmEndpointEmbedder:
    """Embeds with the connection in use at the time of each call.

    The RAG runtime is built once, at startup, when a new install has no connection yet: the user
    enters it later in the Settings window.
    """

    def __init__(self, model: str) -> None:
        self.model = model

    def _current(self) -> OpenAIEmbeddings:
        config = embedding_config()
        return embedding_client(self.model, config.base_url, config.api_key, config.use_llm_key)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._current().embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._current().embed_query(text)


def build_embedder() -> LlmEndpointEmbedder | None:
    """The embedder, or ``None`` when no embedding model is set."""
    model = embedding_config().model
    return LlmEndpointEmbedder(model) if model else None
