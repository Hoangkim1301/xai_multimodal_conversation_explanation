"""Contextual chunker: structure spans plus an LLM note per chunk, embedded with the chunk."""

import threading

import pytest
from langchain_core.messages import AIMessage
from rag_fakes import FakeEmbedder, InMemoryStore

from src.rag.core.ingest import ingest_bytes
from src.rag.core.types import Scope
from src.rag.plugins import chunking
from src.rag.plugins.chunking import ContextualChunker, StructureChunker, build_chunker

MARKDOWN = (
    "# Paper\n\n## 1 Intro\n\nExplanations help users trust a classifier.\n\n"
    "## 2 Method\n\nSHAP attributes a prediction to its features.\n"
)


class FakeLlm:
    def __init__(self, reply="Situates the chunk in the paper.", fail_on=None):
        self.prompts: list[str] = []
        self._reply = reply
        self._fail_on = fail_on
        self._lock = threading.Lock()

    def invoke(self, prompt):
        with self._lock:
            self.prompts.append(prompt)
        if self._fail_on and self._fail_on in prompt:
            raise RuntimeError("endpoint down")
        return AIMessage(content=self._reply)


def _chunker(llm):
    return ContextualChunker(base=StructureChunker(chunk_size=400, chunk_overlap=0), llm=llm)


def test_every_span_keeps_the_structure_offsets_and_gains_a_note():
    base = StructureChunker(chunk_size=400, chunk_overlap=0).split(MARKDOWN)
    spans = _chunker(FakeLlm()).split(MARKDOWN)

    assert [(s.start, s.end, s.section, s.text) for s in spans] == [
        (s.start, s.end, s.section, s.text) for s in base
    ]
    assert {s.context for s in spans} == {"Situates the chunk in the paper."}


def test_the_prompt_carries_the_document_and_the_chunk():
    llm = FakeLlm()
    _chunker(llm).split(MARKDOWN)

    assert len(llm.prompts) == len(
        StructureChunker(chunk_size=400, chunk_overlap=0).split(MARKDOWN)
    )
    assert all(
        "SHAP attributes" in prompt and "<chunk>" in prompt
        for prompt in llm.prompts[:1] + llm.prompts[-1:]
    )
    assert all("Explanations help users" in prompt for prompt in llm.prompts)


def test_a_failed_call_leaves_that_chunk_plain_and_the_rest_noted():
    spans = _chunker(FakeLlm(fail_on="<chunk>\nSHAP")).split(MARKDOWN)

    assert [bool(s.context) for s in spans].count(False) >= 1
    assert any(s.context for s in spans)


def test_content_blocks_keep_only_text_and_the_note_is_capped():
    llm = FakeLlm(reply=[{"type": "reasoning", "text": "x"}, {"type": "text", "text": "y " * 600}])
    spans = _chunker(llm).split(MARKDOWN)

    assert all(len(s.context) <= chunking.MAX_CONTEXT_CHARS for s in spans)


def test_a_long_document_is_windowed_around_the_chunk(monkeypatch):
    monkeypatch.setattr(chunking, "MAX_DOCUMENT_CHARS", 120)
    llm = FakeLlm()
    _chunker(llm).split(MARKDOWN * 5)

    assert all(len(prompt) < 120 + 600 for prompt in llm.prompts)


def test_the_note_is_embedded_and_stored_with_the_chunk():
    store = InMemoryStore()
    ingest_bytes(
        source="paper.md",
        content=MARKDOWN.encode(),
        scope=Scope.global_only(),
        chunker=_chunker(FakeLlm("Note about SHAP paper.")),
        embedder=FakeEmbedder(),
        store=store,
    )
    rows = store.dense_search(FakeEmbedder().embed_query("x"), ("global",), k=100)

    assert rows and all("Note about SHAP paper." in row.text for row in rows)
    assert all(row.text.index("Note about") < row.text.rindex("\n\n") for row in rows)


def test_build_chunker_names_contextual_and_requires_an_llm():
    assert (
        build_chunker("contextual", chunk_size=400, chunk_overlap=0, context_llm=FakeLlm()).name
        == "contextual"
    )
    with pytest.raises(ValueError, match="context_llm"):
        build_chunker("contextual", chunk_size=400, chunk_overlap=0)
