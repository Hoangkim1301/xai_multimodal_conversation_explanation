"""Ingestion jobs and upload routes: chat is not blocked, cancel writes nothing, errors map to HTTP.

The routes run against the real service code with a fake runtime (in-memory store, deterministic
embedder). The slow cases replace the ingest function with one that waits on an event.
"""

import threading
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from rag_fakes import FakeEmbedder, InMemoryStore
from src.config.settings import settings
from src.rag import jobs, service
from src.rag.api import router
from src.rag.core.ingest import IngestCancelled, IngestResult
from src.rag.plugins.chunking import FixedChunker
from structure_fakes import FIXTURE_PDF

MD = b"# Notes\n\nSHAP gives each feature an additive value for one prediction.\n"


@pytest.fixture
def fake_runtime(monkeypatch):
    store = InMemoryStore()
    monkeypatch.setattr(
        service,
        "runtime",
        lambda: service.RagRuntime(
            store=store,
            embedder=FakeEmbedder(),
            chunker=FixedChunker(chunk_size=200, chunk_overlap=20),
        ),
    )
    return store


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(jobs, "_manager", None)
    monkeypatch.setattr(settings, "rag_ingest_workers", 2)
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as test_client:
        yield test_client
    if jobs._manager is not None:
        jobs._manager.shutdown()
    monkeypatch.setattr(jobs, "_manager", None)


def _wait_for(client, job_id, statuses, timeout_s=10.0):
    deadline = time.monotonic() + timeout_s
    while True:
        body = client.get(f"/rag/jobs/{job_id}").json()
        if body["status"] in statuses:
            return body
        if time.monotonic() > deadline:
            raise AssertionError(f"job stuck in {body['status']}: {body}")
        time.sleep(0.02)


def _upload(client, name="notes.md", content=MD, confirm=False):
    return client.post(
        "/rag/uploads",
        files={"file": (name, content, "application/octet-stream")},
        data={"confirm": "true" if confirm else "false"},
    )


def test_a_confirmed_job_does_not_block_the_request_that_started_it(client, monkeypatch):
    started, release = threading.Event(), threading.Event()

    def slow_ingest(name, content, scope, progress, cancel):
        started.set()
        release.wait(timeout=10)
        return IngestResult(document_id="doc", chunks=1)

    monkeypatch.setattr(service, "ingest_content", slow_ingest)

    response = _upload(client, confirm=True)
    # The request returned while the ingest is still parked on the event: it ran off-thread.
    assert response.status_code == 202
    job_id = response.json()["job_id"]
    assert started.wait(timeout=5)
    # A concurrent request is answered while the job is running.
    running = client.get(f"/rag/jobs/{job_id}")
    assert running.status_code == 200
    assert running.json()["status"] == "running"

    release.set()
    assert _wait_for(client, job_id, {"done"})["chunks"] == 1


def test_upload_waits_for_confirmation_by_default(client, monkeypatch):
    calls = []
    monkeypatch.setattr(
        service, "ingest_content", lambda *a, **k: calls.append(a) or IngestResult("d", 1)
    )

    job = _upload(client).json()

    assert job["status"] == "awaiting_confirmation"
    assert calls == []
    assert client.post(f"/rag/uploads/{job['job_id']}/confirm").status_code == 202
    _wait_for(client, job["job_id"], {"done"})
    assert len(calls) == 1


def test_the_real_pipeline_indexes_markdown_and_lists_it(client, fake_runtime):
    job = _upload(client, name="shap.md", confirm=True).json()

    done = _wait_for(client, job["job_id"], {"done"})

    assert done["chunks"] >= 1
    assert done["progress"]["stage"] == "storing"
    documents = client.get("/rag/documents").json()["documents"]
    assert [(d["name"], d["scope"], d["status"]) for d in documents] == [
        ("shap.md", "global", "indexed")
    ]


def test_estimate_for_markdown_counts_chunks_and_makes_no_vlm_calls(client, fake_runtime):
    job = _upload(client).json()

    estimate = client.post(f"/rag/uploads/{job['job_id']}/estimate").json()

    assert estimate["kind"] == "md"
    assert estimate["pages"] is None
    assert estimate["vlm_calls"] == 0
    assert estimate["chunks"] >= 1


def test_estimate_for_a_pdf_with_pdfs_switched_off_says_so(client, monkeypatch):
    monkeypatch.setattr(settings, "rag_parser", "text")
    job = _upload(client, name="paper.pdf", content=FIXTURE_PDF.read_bytes()).json()

    response = client.post(f"/rag/uploads/{job['job_id']}/estimate")

    assert response.status_code == 501
    assert "not available" in response.json()["detail"]


@pytest.mark.parametrize(("parser", "vlm_calls"), [("vlm", 4), ("pdfplumber", 0)])
def test_estimate_for_a_pdf_counts_pages_and_vlm_calls_for_the_configured_parser(
    client, monkeypatch, parser, vlm_calls
):
    monkeypatch.setattr(settings, "rag_parser", parser)
    job = _upload(client, name="paper.pdf", content=FIXTURE_PDF.read_bytes()).json()

    estimate = client.post(f"/rag/uploads/{job['job_id']}/estimate").json()

    assert estimate["pages"] == 4
    assert estimate["vlm_calls"] == vlm_calls


def test_a_pdf_job_ingests_with_the_configured_parser(client, fake_runtime, monkeypatch):
    monkeypatch.setattr(settings, "rag_parser", "pdfplumber")
    job = _upload(client, name="paper.pdf", content=FIXTURE_PDF.read_bytes(), confirm=True).json()

    done = _wait_for(client, job["job_id"], {"done"})

    assert done["chunks"] > 1
    assert fake_runtime.get(done["document_id"]).parser == "pdfplumber"


def test_a_corrupt_pdf_job_fails_with_a_clear_message(client, fake_runtime):
    job = _upload(client, name="paper.pdf", content=b"%PDF-1.4 body", confirm=True).json()

    failed = _wait_for(client, job["job_id"], {"failed"})

    assert "not a readable PDF" in failed["error"]


def test_cancel_before_start_writes_nothing_and_drops_the_bytes(client, fake_runtime):
    job = _upload(client).json()

    cancelled = client.post(f"/rag/jobs/{job['job_id']}/cancel")

    assert cancelled.json()["status"] == "cancelled"
    assert client.post(f"/rag/uploads/{job['job_id']}/estimate").status_code == 409
    assert client.post(f"/rag/uploads/{job['job_id']}/confirm").status_code == 409
    assert fake_runtime._rows == []


def test_cancel_during_embedding_leaves_no_partial_index(client, fake_runtime, monkeypatch):
    class BlockingEmbedder(FakeEmbedder):
        def __init__(self):
            self.started = threading.Event()
            self.release = threading.Event()

        def embed_documents(self, texts):
            self.started.set()
            self.release.wait(timeout=10)
            return super().embed_documents(texts)

    embedder = BlockingEmbedder()
    monkeypatch.setattr(
        service,
        "runtime",
        lambda: service.RagRuntime(
            store=fake_runtime,
            embedder=embedder,
            chunker=FixedChunker(chunk_size=20, chunk_overlap=0),
        ),
    )
    job = _upload(client, confirm=True).json()
    assert embedder.started.wait(timeout=5)

    response = client.post(f"/rag/jobs/{job['job_id']}/cancel")
    embedder.release.set()

    assert response.json()["status"] == "running"
    assert _wait_for(client, job["job_id"], {"cancelled"})["status"] == "cancelled"
    assert fake_runtime._rows == []
    assert client.get("/rag/documents").json()["documents"] == []


def test_cancel_of_a_finished_job_is_a_conflict(client, fake_runtime):
    job = _upload(client, confirm=True).json()
    _wait_for(client, job["job_id"], {"done"})

    assert client.post(f"/rag/jobs/{job['job_id']}/cancel").status_code == 409


def test_a_cancel_check_inside_ingest_raises_before_any_write(fake_runtime):
    from src.rag.core.ingest import ingest_bytes
    from src.rag.core.types import Scope

    with pytest.raises(IngestCancelled):
        ingest_bytes(
            source="a.md",
            content=MD,
            scope=Scope.global_only(),
            chunker=FixedChunker(chunk_size=20, chunk_overlap=0),
            embedder=FakeEmbedder(),
            store=fake_runtime,
            cancel=lambda: True,
        )
    assert fake_runtime._rows == []


def test_unknown_job_is_404(client):
    assert client.get("/rag/jobs/does-not-exist").status_code == 404
    assert client.post("/rag/jobs/does-not-exist/cancel").status_code == 404


def test_oversize_upload_is_413(client, monkeypatch):
    monkeypatch.setattr(settings, "rag_max_upload_mb", 1)

    response = _upload(client, content=b"x" * (1024 * 1024 + 1))

    assert response.status_code == 413


def test_wrong_type_upload_is_415(client):
    assert _upload(client, name="model.exe", content=b"MZ").status_code == 415
    assert _upload(client, name="fake.pdf", content=b"plain text").status_code == 415


def test_empty_upload_is_422(client):
    assert _upload(client, content=b"").status_code == 422


def test_every_upload_is_global_even_if_a_scope_field_is_sent(client, fake_runtime):
    job = client.post(
        "/rag/uploads",
        files={"file": ("notes.md", MD, "application/octet-stream")},
        data={"scope": "model-a", "confirm": "true"},
    ).json()

    assert job["scope"] == "global"
    _wait_for(client, job["job_id"], {"done"})
    assert client.get("/rag/documents").json()["documents"][0]["scope"] == "global"


def test_documents_list_shows_only_global_documents(client, fake_runtime):
    from src.rag.core.ingest import ingest_bytes
    from src.rag.core.types import Scope

    ingest_bytes(
        source="eval.md",
        content=MD,
        scope=Scope.for_model("eval-vlm-structure"),
        chunker=FixedChunker(chunk_size=20, chunk_overlap=0),
        embedder=FakeEmbedder(),
        store=fake_runtime,
    )
    job = _upload(client, name="shap.md", confirm=True).json()
    _wait_for(client, job["job_id"], {"done"})

    names = [d["name"] for d in client.get("/rag/documents").json()["documents"]]

    assert names == ["shap.md"]


def test_delete_document_removes_it_and_unknown_is_404(client, fake_runtime):
    job = _upload(client, confirm=True).json()
    done = _wait_for(client, job["job_id"], {"done"})

    assert client.delete(f"/rag/documents/{done['document_id']}").status_code == 204
    assert client.get("/rag/documents").json()["documents"] == []
    assert client.delete(f"/rag/documents/{done['document_id']}").status_code == 404


def test_the_filename_is_sanitised_in_the_job(client):
    job = _upload(client, name="../../my notes (v2).md").json()

    assert job["name"] == "my notes _v2.md"
