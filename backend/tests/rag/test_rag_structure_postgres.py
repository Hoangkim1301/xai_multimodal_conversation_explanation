"""Integration: structured PDF ingest on the real store (pgvector table, keyword indexes, records).

Uses the rag-postgres container from ``test_rag_postgres_docker``. Only the embedder is faked and
the parser is pdfplumber (no model endpoint). Marked ``rag_integration``; skipped without Docker.
"""

import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from rag_fakes import FakeEmbedder
from structure_fakes import FIXTURE_PDF
from test_rag_postgres_docker import _docker_available, rag_database_url  # noqa: F401

from src.config.settings import settings
from src.rag import jobs, service
from src.rag.api import router
from src.rag.core.types import RagConfig, Scope
from src.rag.plugins import embedding

pytestmark = [
    pytest.mark.rag_integration,
    pytest.mark.skipif(not _docker_available(), reason="Docker is not available"),
]


@pytest.fixture
def live_pdf_settings(monkeypatch, rag_database_url):  # noqa: F811
    monkeypatch.setattr(settings, "rag_database_url", rag_database_url)
    monkeypatch.setattr(settings, "rag_embed_dim", 64)
    monkeypatch.setattr(settings, "rag_top_k", 50)
    monkeypatch.setattr(settings, "rag_parser", "pdfplumber")
    monkeypatch.setattr(settings, "rag_chunker", "structure")
    monkeypatch.setattr(embedding, "build_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(service, "_runtime", None)
    return monkeypatch


def _pdf_path(tmp_path):
    pdf = tmp_path / "structure_sample.pdf"
    pdf.write_bytes(FIXTURE_PDF.read_bytes())
    return pdf


def test_a_pdf_ingested_into_postgres_is_cited_with_its_section_path(
    live_pdf_settings, tmp_path, monkeypatch
):
    monkeypatch.setattr(settings, "rag_retriever", "dense")
    result = service.ingest_file(_pdf_path(tmp_path), Scope.global_only())

    text, _artifact = service.search_passages(
        "SHAP attributes each prediction to its input features using Shapley values", None
    )

    assert result.chunks > 1
    assert "structure_sample.pdf, section 2 Method > 2.1 Explainers (chars" in text


def test_the_parsed_markdown_is_stored_and_rechunked_without_parsing_again(
    live_pdf_settings, tmp_path, monkeypatch
):
    result = service.ingest_file(_pdf_path(tmp_path), Scope.global_only())
    stored = service.runtime().store.get(result.document_id)
    assert stored.parser == "pdfplumber"
    assert stored.chunker == "structure"
    assert "LIME fits a local linear surrogate" in stored.markdown

    def no_parsing(*_args, **_kwargs):
        raise AssertionError("rechunk must not call a parser")

    monkeypatch.setattr(service, "pdf_parser", no_parsing)
    monkeypatch.setattr(settings, "rag_chunker", "fixed")
    monkeypatch.setattr(service, "_runtime", None)

    again = service.rechunk_stored_document("structure_sample.pdf")

    assert again.document_id == result.document_id
    assert service.runtime().store.get(result.document_id).chunker == "fixed"


def test_a_pdf_uploaded_through_the_job_route_gets_its_section_path_in_a_bm25_hit(
    live_pdf_settings, monkeypatch
):
    monkeypatch.setattr(jobs, "_manager", None)
    monkeypatch.setattr(settings, "rag_ingest_workers", 2)
    monkeypatch.setattr(settings, "rag_retriever", "bm25")
    app = FastAPI()
    app.include_router(router)
    try:
        with TestClient(app) as client:
            job = client.post(
                "/rag/uploads",
                files={
                    "file": ("structure_sample.pdf", FIXTURE_PDF.read_bytes(), "application/pdf")
                },
                data={"scope": "global", "confirm": "true"},
            ).json()
            state = _wait_until_done(client, job["job_id"])
    finally:
        if jobs._manager is not None:
            jobs._manager.shutdown()
        monkeypatch.setattr(jobs, "_manager", None)

    assert state["status"] == "done", state
    config = RagConfig(scope=Scope.global_only(), top_k=10, retriever="bm25")
    chunks, mode = service.retrieve("DeepLIFT compares activations reference input", config)

    assert mode == "bm25"
    hit = next(chunk for chunk in chunks if "DeepLIFT" in chunk.text)
    assert hit.section == "2 Method > 2.1 Explainers"
    assert hit.text.startswith("2 Method > 2.1 Explainers\n\n")


def _wait_until_done(client, job_id, timeout_s=60.0):
    deadline = time.monotonic() + timeout_s
    while True:
        body = client.get(f"/rag/jobs/{job_id}").json()
        if body["status"] in {"done", "failed", "cancelled"}:
            return body
        if time.monotonic() > deadline:
            raise AssertionError(f"job stuck in {body['status']}: {body}")
        time.sleep(0.05)
