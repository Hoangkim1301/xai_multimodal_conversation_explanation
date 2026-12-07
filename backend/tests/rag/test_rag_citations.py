"""Citations show the section path of a structured chunk; the search tool returns it end to end."""

from rag_fakes import FakeEmbedder, InMemoryStore
from structure_fakes import FIXTURE_PDF, FakeVlm

from src.config.settings import settings
from src.rag import service
from src.rag.core.format import format_passages
from src.rag.core.ingest import ingest_bytes
from src.rag.core.types import Chunk, Scope
from src.rag.plugin import search_documents
from src.rag.plugins.chunking import StructureChunker
from src.rag.plugins.parsers import VlmParser


def _chunk(section: str = "") -> Chunk:
    return Chunk(
        chunk_id="doc:0",
        document_id="doc",
        text=f"{section}\n\nSHAP attributes a prediction." if section else "SHAP.",
        source="paper.pdf",
        scope="global",
        start=10,
        end=40,
        section=section,
    )


def test_a_citation_names_the_section_path_when_there_is_one():
    out = format_passages([_chunk("2 Method > 2.1 Explainers")], mode="dense", max_tokens=1500).text

    assert "[1] paper.pdf, section 2 Method > 2.1 Explainers (chars 10-40)" in out


def test_a_citation_without_a_section_keeps_the_plain_form():
    out = format_passages([_chunk()], mode="dense", max_tokens=1500).text

    assert "[1] paper.pdf (chars 10-40)" in out
    assert "section" not in out


def test_the_search_tool_cites_the_section_of_a_pdf_passage(monkeypatch):
    store = InMemoryStore()
    embedder = FakeEmbedder()
    ingest_bytes(
        source="paper.pdf",
        content=FIXTURE_PDF.read_bytes(),
        scope=Scope.global_only(),
        chunker=StructureChunker(chunk_size=400, chunk_overlap=20),
        embedder=embedder,
        store=store,
        parser=VlmParser(llm=FakeVlm(), concurrency=2),
    )
    built = service.RagRuntime(
        store=store,
        embedder=embedder,
        chunker=StructureChunker(chunk_size=400, chunk_overlap=20),
    )
    monkeypatch.setattr(service, "runtime", lambda: built)
    monkeypatch.setattr(settings, "rag_retriever", "dense")

    text = search_documents.invoke(
        {"query": "SHAP attributes each prediction to its input features using Shapley values"}
    )

    assert "paper.pdf, section 2 Method > 2.1 Explainers (chars" in text
    assert "SHAP attributes each prediction" in text
