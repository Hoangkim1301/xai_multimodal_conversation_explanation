"""Retrievers. Each one applies the scope of the call; the scope labels come from RagConfig."""

from src.rag.core.types import Chunk, ChunkStore, Embedder, RagConfig


class DenseRetriever:
    """Vector search. The store is always searched with the labels of the call's scope."""

    def __init__(self, *, store: ChunkStore, embedder: Embedder) -> None:
        self._store = store
        self._embedder = embedder

    def retrieve(self, query: str, config: RagConfig) -> list[Chunk]:
        vector = self._embedder.embed_query(query)
        return self._store.dense_search(vector, config.scope.labels(), config.top_k)
