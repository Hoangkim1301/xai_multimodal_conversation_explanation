"""PDF ingest through the core: each parser and chunker, stored markdown, and re-chunking without
new parser calls. Uses a fake VLM, so no model endpoint is needed."""

import pytest
from rag_fakes import FakeEmbedder, InMemoryStore
from structure_fakes import FIXTURE_PDF, FakeVlm

from src.rag.core.ingest import ingest_bytes, rechunk_document
from src.rag.core.types import Scope
from src.rag.plugins.chunking import FixedChunker, StructureChunker
from src.rag.plugins.parsers import PdfplumberParser, VlmParser

PDF = FIXTURE_PDF.read_bytes()


def _chunker(name):
    if name == "fixed":
        return FixedChunker(chunk_size=400, chunk_overlap=20)
    return StructureChunker(chunk_size=400, chunk_overlap=20)


def _parser(name, vlm):
    if name == "vlm":
        return VlmParser(llm=vlm, concurrency=2)
    return PdfplumberParser()


def _ingest(store, *, parser, chunker):
    return ingest_bytes(
        source="paper.pdf",
        content=PDF,
        scope=Scope.global_only(),
        chunker=_chunker(chunker),
        embedder=FakeEmbedder(),
        store=store,
        parser=parser,
    )


def _chunk_containing(store, needle):
    rows = store.dense_search(FakeEmbedder().embed_query(needle), ("global",), k=1000)
    [chunk] = [c for c in rows if needle in c.text]
    return chunk


@pytest.mark.parametrize("parser_name", ["vlm", "pdfplumber"])
@pytest.mark.parametrize("chunker_name", ["fixed", "structure"])
def test_a_pdf_ingests_under_each_parser_and_chunker_setting(parser_name, chunker_name):
    store = InMemoryStore()
    vlm = FakeVlm()

    result = _ingest(store, parser=_parser(parser_name, vlm), chunker=chunker_name)

    assert result.chunks > 0
    record = store.get(result.document_id)
    assert record.parser == parser_name
    assert record.chunker == chunker_name
    assert "Introduction" in record.markdown


def test_the_parsed_markdown_is_stored_with_the_document():
    store = InMemoryStore()
    vlm = FakeVlm()

    result = _ingest(store, parser=VlmParser(llm=vlm, concurrency=2), chunker="fixed")

    markdown = store.get(result.document_id).markdown
    assert "LIME fits a local linear surrogate" in markdown
    assert "| SHAP | 0.91 |" in markdown
    assert "## 2.2 Results" in markdown


def test_a_section_path_is_carried_across_pages_into_the_chunks():
    store = InMemoryStore()
    vlm = FakeVlm()
    _ingest(store, parser=VlmParser(llm=vlm, concurrency=2), chunker="structure")

    lime = _chunk_containing(store, "LIME fits a local linear surrogate")
    later_page = _chunk_containing(store, "held-out split has 200 instances")

    assert lime.section == "2 Method > 2.1 Explainers"
    assert later_page.section == "2 Method > 2.2 Results"
    assert lime.text.startswith("2 Method > 2.1 Explainers\n\n")


def test_pdfplumber_headings_give_the_same_section_path_as_the_vlm():
    store = InMemoryStore()
    _ingest(store, parser=PdfplumberParser(), chunker="structure")

    lime = _chunk_containing(store, "LIME fits a local linear surrogate")

    assert lime.section == "2 Method > 2.1 Explainers"


def test_a_caption_and_its_table_are_stored_in_the_same_chunk():
    store = InMemoryStore()
    vlm = FakeVlm()
    _ingest(store, parser=VlmParser(llm=vlm, concurrency=2), chunker="structure")

    table = _chunk_containing(store, "| SHAP | 0.91 |")

    assert "Table 1: Accuracy by model on the sample task." in table.text


def test_rechunking_uses_the_stored_markdown_and_makes_no_parser_calls():
    store = InMemoryStore()
    vlm = FakeVlm()
    result = _ingest(store, parser=VlmParser(llm=vlm, concurrency=2), chunker="structure")
    pages_parsed = vlm.calls
    assert pages_parsed == 4

    again = rechunk_document(
        result.document_id,
        chunker=FixedChunker(chunk_size=200, chunk_overlap=20),
        embedder=FakeEmbedder(),
        store=store,
    )

    assert vlm.calls == pages_parsed
    assert again.document_id == result.document_id
    assert store.get(result.document_id).chunker == "fixed"
    assert _chunk_containing(store, "LIME fits a local linear surrogate").section == ""


def test_rechunking_back_to_structure_restores_the_section_paths():
    store = InMemoryStore()
    vlm = FakeVlm()
    result = _ingest(store, parser=VlmParser(llm=vlm, concurrency=2), chunker="fixed")

    rechunk_document(
        result.document_id,
        chunker=StructureChunker(chunk_size=400, chunk_overlap=20),
        embedder=FakeEmbedder(),
        store=store,
    )

    assert vlm.calls == 4
    assert _chunk_containing(store, "LIME fits").section == "2 Method > 2.1 Explainers"


def test_rechunking_an_unknown_document_is_refused():
    with pytest.raises(ValueError, match="No stored document"):
        rechunk_document(
            "missing",
            chunker=FixedChunker(chunk_size=200, chunk_overlap=20),
            embedder=FakeEmbedder(),
            store=InMemoryStore(),
        )


def test_a_pdf_without_a_parser_is_refused_with_the_setting_to_change():
    with pytest.raises(ValueError, match="RAG_PARSER"):
        ingest_bytes(
            source="paper.pdf",
            content=PDF,
            scope=Scope.global_only(),
            chunker=_chunker("fixed"),
            embedder=FakeEmbedder(),
            store=InMemoryStore(),
        )


def test_markdown_ingest_still_stores_the_text_parser_name():
    store = InMemoryStore()
    result = ingest_bytes(
        source="notes.md",
        content=b"# 1 Intro\n\nSHAP explains.\n",
        scope=Scope.global_only(),
        chunker=_chunker("structure"),
        embedder=FakeEmbedder(),
        store=store,
    )

    record = store.get(result.document_id)
    assert record.parser == "text"
    assert record.markdown == "# 1 Intro\n\nSHAP explains.\n"
