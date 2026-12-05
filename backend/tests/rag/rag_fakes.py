"""Fakes for the RAG tests: a deterministic embedder and an in-memory chunk store.

The store applies the scope labels it is given, the same way the Postgres store does, so
scope tests exercise the retriever's filter rather than the fake's behaviour.
"""

import math
import re
import zlib

from src.rag.core.types import Chunk, DocumentRecord, DocumentSummary

FAKE_DIM = 64


class FakeEmbedder:
    """Bag-of-words hashing into ``FAKE_DIM`` dimensions. Same text, same vector, always."""

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * FAKE_DIM
        for word in text.lower().split():
            vector[zlib.crc32(word.encode("utf-8")) % FAKE_DIM] += 1.0
        norm = math.sqrt(sum(x * x for x in vector)) or 1.0
        return [x / norm for x in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]


class InMemoryStore:
    """Holds chunks and their vectors. Records every label set it was searched with."""

    def __init__(self) -> None:
        self._rows: list[tuple[Chunk, list[float]]] = []
        self.searched_labels: list[tuple[str, ...]] = []
        self.keyword_calls: list[tuple[str, tuple[str, ...]]] = []
        self._records: dict[str, DocumentRecord] = {}

    def replace_document(self, document_id, chunks, vectors, record=None) -> None:
        self._rows = [row for row in self._rows if row[0].document_id != document_id]
        self._rows.extend(zip(chunks, vectors, strict=True))
        if record is not None:
            self._records[document_id] = record

    def get(self, document_id) -> DocumentRecord | None:
        return self._records.get(document_id)

    def find(self, ref) -> list[DocumentRecord]:
        return [r for r in self._records.values() if ref in (r.document_id, r.source)]

    def dense_search(self, vector, labels, k) -> list[Chunk]:
        self.searched_labels.append(tuple(labels))
        allowed = [(chunk, vec) for chunk, vec in self._rows if chunk.scope in labels]
        scored = sorted(
            allowed,
            key=lambda row: -sum(a * b for a, b in zip(row[1], vector, strict=True)),
        )
        return [chunk for chunk, _ in scored[:k]]

    def list_documents(self) -> list[DocumentSummary]:
        summaries: dict[str, DocumentSummary] = {}
        for chunk, _ in self._rows:
            previous = summaries.get(chunk.document_id)
            count = previous.chunks + 1 if previous else 1
            summaries[chunk.document_id] = DocumentSummary(
                document_id=chunk.document_id,
                name=chunk.source,
                scope=chunk.scope,
                chunks=count,
            )
        return list(summaries.values())

    def delete_document(self, document_id) -> bool:
        before = len(self._rows)
        self._rows = [row for row in self._rows if row[0].document_id != document_id]
        self._records.pop(document_id, None)
        return len(self._rows) < before

    def keyword_search(self, query, labels, k, engine) -> list[Chunk]:
        """Counts shared query words, a stand-in for BM25 (the real scoring is tested in Docker)."""
        self.keyword_calls.append((engine, tuple(labels)))
        terms = set(re.findall(r"\w+", query.lower()))
        scored = []
        for chunk, _ in self._rows:
            if chunk.scope not in labels:
                continue
            words = re.findall(r"\w+", chunk.text.lower())
            score = sum(1 for term in terms if term in words)
            if score:
                scored.append((score, chunk))
        scored.sort(key=lambda item: -item[0])
        return [chunk for _, chunk in scored[:k]]
