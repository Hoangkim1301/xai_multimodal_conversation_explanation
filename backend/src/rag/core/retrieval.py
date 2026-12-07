"""Retrievers. Each one applies the scope of the call; the scope labels come from RagConfig.

Every arm implements ``retrieve(query, RagConfig) -> list[Chunk]``. ``plan_retrieval`` decides which
arm runs for a requested retriever name and whether an embedder is present, and names the mode
the tool result reports.
"""

from dataclasses import dataclass, replace

from src.rag.core.fusion import rrf_fuse
from src.rag.core.types import RETRIEVER_NAMES, Chunk, ChunkStore, Embedder, RagConfig, Retriever

HYBRID_CANDIDATES = 20
"""Chunks each arm contributes to the fusion, at least. RRF needs more than the final top_k."""


class DenseRetriever:
    """Vector search. The store is always searched with the labels of the call's scope."""

    def __init__(self, *, store: ChunkStore, embedder: Embedder) -> None:
        self._store = store
        self._embedder = embedder

    def retrieve(self, query: str, config: RagConfig) -> list[Chunk]:
        vector = self._embedder.embed_query(query)
        return self._store.dense_search(vector, config.scope.labels(), config.top_k)


class KeywordRetriever:
    """Keyword search: ``bm25`` (pg_textsearch) or ``tsvector`` (ts_rank_cd, the ablation)."""

    def __init__(self, *, store: ChunkStore, engine: str) -> None:
        if engine not in ("bm25", "tsvector"):
            raise ValueError(f"Unknown keyword engine: {engine}")
        self._store = store
        self._engine = engine

    def retrieve(self, query: str, config: RagConfig) -> list[Chunk]:
        return self._store.keyword_search(
            query, config.scope.labels(), config.top_k, engine=self._engine
        )


class HybridRetriever:
    """Dense and BM25 rankings fused with reciprocal rank fusion (``config.rrf_k``)."""

    def __init__(self, *, dense: Retriever, keyword: Retriever) -> None:
        self._dense = dense
        self._keyword = keyword

    def retrieve(self, query: str, config: RagConfig) -> list[Chunk]:
        candidates = replace(config, top_k=max(config.top_k, HYBRID_CANDIDATES))
        dense_hits = self._dense.retrieve(query, candidates)
        keyword_hits = self._keyword.retrieve(query, candidates)
        return rrf_fuse([dense_hits, keyword_hits], k=config.rrf_k, top_k=config.top_k)


@dataclass(frozen=True)
class RetrievalPlan:
    """The arm that runs and the mode label the tool result shows."""

    arm: str
    mode: str


def plan_retrieval(requested: str, *, has_embedder: bool) -> RetrievalPlan:
    """Map ``RAG_RETRIEVER`` to the arm that can run. Without an embedder only keyword search runs.

    ``dense`` and ``hybrid`` need vectors, so without an embedder both degrade to BM25 and the
    mode says so.
    """
    if requested not in RETRIEVER_NAMES:
        raise ValueError(f"Unknown retriever: {requested}")
    if requested in ("tsvector", "bm25") or has_embedder:
        return RetrievalPlan(arm=requested, mode=requested)
    return RetrievalPlan(arm="bm25", mode="bm25 (no embedder)")


def build_retriever(arm: str, *, store: ChunkStore, embedder: Embedder | None) -> Retriever:
    """The retriever for an arm from ``plan_retrieval``. Dense and hybrid need ``embedder``."""
    if arm in ("tsvector", "bm25"):
        return KeywordRetriever(store=store, engine=arm)
    if embedder is None:
        raise ValueError(f"The {arm} retriever needs an embedder.")
    dense = DenseRetriever(store=store, embedder=embedder)
    if arm == "dense":
        return dense
    if arm == "hybrid":
        return HybridRetriever(dense=dense, keyword=KeywordRetriever(store=store, engine="bm25"))
    raise ValueError(f"Unknown retriever: {arm}")
