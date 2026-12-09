"""Pure types of the document RAG plugin.

Nothing here imports a third-party library. The plugins package supplies the
store, embedder and chunker implementations that satisfy these protocols.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

GLOBAL_LABEL = "global"
"""Scope label of documents visible to every model."""


@dataclass(frozen=True)
class Scope:
    """Which documents a search or an ingest applies to.

    A model scope sees its own documents plus the global ones. The labels returned by
    :meth:`labels` are the only values a search may filter on, so the retriever cannot
    return another model's documents.
    """

    model_id: str | None = None

    @classmethod
    def global_only(cls) -> Scope:
        return cls(None)

    @classmethod
    def for_model(cls, model_id: str | None) -> Scope:
        if not model_id:
            return cls(None)
        if model_id == GLOBAL_LABEL:
            raise ValueError(f"'{GLOBAL_LABEL}' is reserved and cannot be a model id")
        return cls(model_id)

    def labels(self) -> tuple[str, ...]:
        """Scope labels a search may match: global, plus this model when set."""
        if self.model_id is None:
            return (GLOBAL_LABEL,)
        return (GLOBAL_LABEL, self.model_id)

    @property
    def storage_label(self) -> str:
        """The label a document ingested under this scope is stored with."""
        return GLOBAL_LABEL if self.model_id is None else self.model_id


RETRIEVER_NAMES = ("dense", "tsvector", "bm25", "hybrid")
"""Values of ``RagConfig.retriever`` (``RAG_RETRIEVER``)."""

RERANKER_NAMES = ("none", "endpoint", "llm")
"""Values of ``RagConfig.reranker`` (``RAG_RERANKER``)."""


@dataclass(frozen=True)
class RagConfig:
    """Query-time retrieval settings for one call."""

    scope: Scope = field(default_factory=Scope.global_only)
    top_k: int = 5
    retriever: str = "dense"
    rrf_k: int = 60
    reranker: str = "none"
    """``none`` skips reranking; ``endpoint`` or ``llm`` reorder a larger candidate pool."""


@dataclass(frozen=True)
class Chunk:
    """A passage of a document, with what a citation needs.

    ``text`` is what gets embedded and returned; for structured chunks it starts with the
    section path. ``start``/``end`` are offsets into the stored markdown, without that prefix.
    """

    chunk_id: str
    document_id: str
    text: str
    source: str
    scope: str
    start: int
    end: int
    section: str = ""


@dataclass(frozen=True)
class Span:
    """A piece of text and its character offsets in the source document."""

    text: str
    start: int
    end: int
    section: str = ""
    """Section path (``"4 Method > 4.2 DeepLIFT"``) the span sits under; empty when none."""
    context: str = ""
    """Short LLM-written note placing the span in its document (contextual chunker); else empty."""


@dataclass(frozen=True)
class DocumentRecord:
    """A document as stored: its parsed markdown and the switches it was ingested with."""

    document_id: str
    source: str
    scope: str
    parser: str
    chunker: str
    markdown: str


class Chunker(Protocol):
    name: str

    def split(self, text: str) -> list[Span]: ...


class DocumentStore(Protocol):
    """Document records: the parsed markdown and switches of each stored document.

    Written by ``ChunkStore.replace_document`` in the same transaction as the chunks.
    """

    def get(self, document_id: str) -> DocumentRecord | None: ...

    def find(self, ref: str) -> list[DocumentRecord]:
        """Records whose document id or source file name equals ``ref``."""
        ...


class Embedder(Protocol):
    def embed_query(self, text: str) -> list[float]: ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...


@dataclass(frozen=True)
class DocumentSummary:
    """One stored document, as the document list shows it."""

    document_id: str
    name: str
    scope: str
    chunks: int


class ChunkStore(DocumentStore, Protocol):
    def replace_document(
        self,
        document_id: str,
        chunks: list[Chunk],
        vectors: list[list[float]],
        record: DocumentRecord | None = None,
    ) -> None:
        """Replace every stored chunk of ``document_id`` with ``chunks``, all or nothing.

        When ``record`` is given, its document record is written in the same transaction.
        """
        ...

    def dense_search(self, vector: list[float], labels: tuple[str, ...], k: int) -> list[Chunk]:
        """Nearest chunks whose scope label is one of ``labels``, best first."""
        ...

    def list_documents(self) -> list[DocumentSummary]: ...

    def delete_document(self, document_id: str) -> bool:
        """Remove every chunk of ``document_id``. False when nothing was stored under it."""
        ...

    def keyword_search(
        self, query: str, labels: tuple[str, ...], k: int, engine: str
    ) -> list[Chunk]:
        """Chunks matching any query term, best first. ``engine`` is ``bm25`` or ``tsvector``.

        Only chunks whose scope label is one of ``labels`` may be returned.
        """
        ...


class Retriever(Protocol):
    def retrieve(self, query: str, config: RagConfig) -> list[Chunk]: ...


class Reranker(Protocol):
    """Reorders candidates by relevance to the query, best first. Shaped like LangChain's
    ``compress_documents(documents, query)``, with the query first. May return fewer documents."""

    def rerank(self, query: str, docs: list[Chunk]) -> list[Chunk]: ...
