"""Embedder for document RAG: an OpenAI-compatible ``/embeddings`` route (bge-m3 by default).

The endpoint defaults to the agent's LLM endpoint and key (``llm_config()``), so one server
can serve both. ``RAG_EMBED_BASE_URL`` and ``RAG_EMBED_MODEL`` override them. An empty
``RAG_EMBED_MODEL`` means no embedder: keyword search only, and no ingest.
"""

from langchain_openai import OpenAIEmbeddings

from src.config.runtime_config import client_api_key, llm_config
from src.config.settings import settings


def build_embedder() -> OpenAIEmbeddings | None:
    """The embedder, or ``None`` when ``RAG_EMBED_MODEL`` is empty."""
    model = settings.rag_embed_model.strip()
    if not model:
        return None
    config = llm_config()
    base_url = settings.rag_embed_base_url.strip() or config.base_url
    return OpenAIEmbeddings(
        model=model,
        base_url=base_url,
        api_key=client_api_key(config),
        # The endpoint takes raw strings; LangChain's token-length check would need tiktoken.
        check_embedding_ctx_length=False,
    )
