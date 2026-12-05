"""``python -m src.rag rechunk <doc>`` and the service wiring that picks the parser and chunker."""

import pytest
from rag_fakes import FakeEmbedder, InMemoryStore
from structure_fakes import FIXTURE_PDF, FakeVlm

from src.config.settings import settings
from src.rag import __main__ as cli
from src.rag import service
from src.rag.core.ingest import ParserUnavailable, ingest_bytes
from src.rag.core.types import DocumentRecord, Scope
from src.rag.plugins.chunking import FixedChunker, StructureChunker
from src.rag.plugins.parsers import PdfplumberParser, VlmParser


@pytest.fixture
def stored(monkeypatch):
    """A runtime with one structure-ingested PDF in an in-memory store."""
    store, embedder = InMemoryStore(), FakeEmbedder()
    vlm = FakeVlm()
    result = ingest_bytes(
        source="paper.pdf",
        content=FIXTURE_PDF.read_bytes(),
        scope=Scope.global_only(),
        chunker=StructureChunker(chunk_size=400, chunk_overlap=20),
        embedder=embedder,
        store=store,
        parser=VlmParser(llm=vlm, concurrency=2),
    )
    built = service.RagRuntime(
        store=store,
        embedder=embedder,
        chunker=FixedChunker(chunk_size=200, chunk_overlap=20),
    )
    monkeypatch.setattr(service, "runtime", lambda: built)
    return {"vlm": vlm, "store": store, "doc_id": result.document_id}


def test_rechunk_command_rechunks_by_source_name_and_makes_no_vlm_call(stored, capsys):
    pages_before = stored["vlm"].calls

    code = cli.main(["rechunk", "paper.pdf"])

    assert code == 0
    assert stored["vlm"].calls == pages_before
    assert stored["store"].get(stored["doc_id"]).chunker == "fixed"
    assert "re-chunked paper.pdf" in capsys.readouterr().out


def test_rechunk_command_accepts_a_document_id(stored):
    assert cli.main(["rechunk", stored["doc_id"]]) == 0


def test_rechunk_of_an_unknown_document_is_reported_with_exit_code_one(stored, capsys):
    assert cli.main(["rechunk", "nope.pdf"]) == 1
    assert "No stored document matches 'nope.pdf'" in capsys.readouterr().err


def test_rechunk_of_an_ambiguous_name_asks_for_the_document_id(stored):
    store = stored["store"]
    record = store.get(stored["doc_id"])
    store.replace_document(
        "other-id",
        [],
        [],
        record=DocumentRecord(
            document_id="other-id",
            source=record.source,
            scope="model-a",
            parser=record.parser,
            chunker=record.chunker,
            markdown=record.markdown,
        ),
    )

    with pytest.raises(ValueError, match="matches 2 documents"):
        service.rechunk_stored_document("paper.pdf")


def test_the_pdf_parser_follows_rag_parser(monkeypatch):
    monkeypatch.setattr(settings, "rag_parser", "pdfplumber")

    assert isinstance(service.pdf_parser(), PdfplumberParser)


def test_rag_parser_text_refuses_pdfs_with_a_clear_message(monkeypatch):
    monkeypatch.setattr(settings, "rag_parser", "text")

    with pytest.raises(ParserUnavailable, match="not available"):
        service.pdf_parser()


def test_ingest_file_of_a_pdf_uses_the_configured_parser_and_records_it(monkeypatch, tmp_path):
    store, embedder = InMemoryStore(), FakeEmbedder()
    built = service.RagRuntime(
        store=store,
        embedder=embedder,
        chunker=StructureChunker(chunk_size=400, chunk_overlap=20),
    )
    monkeypatch.setattr(service, "runtime", lambda: built)
    monkeypatch.setattr(settings, "rag_parser", "pdfplumber")
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(FIXTURE_PDF.read_bytes())

    result = service.ingest_file(pdf, Scope.global_only())

    record = store.get(result.document_id)
    assert record.parser == "pdfplumber"
    assert record.chunker == "structure"
