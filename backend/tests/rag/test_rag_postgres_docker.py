"""Integration: the real rag-postgres image, the real store, the real search tool.

Only the embedder is faked (deterministic, no endpoint). Marked ``rag_integration``. Skipped
when Docker is not available, so a plain ``pytest`` run on a machine without Docker stays green.
"""

# ruff: noqa: S105, S603, S607, PERF203 - test-only throwaway password and local docker/psql calls

import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest
from rag_fakes import FakeEmbedder

from src.config.settings import settings
from src.rag import service
from src.rag.core.types import RagConfig, Scope
from src.rag.plugin import search_documents
from src.rag.plugins import embedding

BACKEND = Path(__file__).resolve().parents[2]
IMAGE_CONTEXT = BACKEND.parent / "docker" / "rag-postgres"
IMAGE = "simxai-rag-postgres:test"
PASSWORD = "rag-test-only-password"


def _docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=60).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


pytestmark = [
    pytest.mark.rag_integration,
    pytest.mark.skipif(not _docker_available(), reason="Docker is not available"),
]


def _published_port(container: str) -> int:
    output = subprocess.run(
        ["docker", "port", container, "5432"], capture_output=True, text=True, check=True
    ).stdout
    return int(output.strip().splitlines()[0].rsplit(":", 1)[1])


def _wait_until_ready(url: str, timeout_s: float = 120) -> None:
    import psycopg

    deadline = time.monotonic() + timeout_s
    while True:
        try:
            with psycopg.connect(url, connect_timeout=2) as conn:
                conn.execute("SELECT 1")
            return
        except psycopg.OperationalError:
            if time.monotonic() > deadline:
                raise
            time.sleep(1)


@pytest.fixture(scope="module")
def rag_database_url():
    subprocess.run(["docker", "build", "-t", IMAGE, str(IMAGE_CONTEXT)], check=True, timeout=1500)
    name = f"rag-test-{uuid.uuid4().hex[:8]}"
    subprocess.run(
        [
            "docker",
            "run",
            "-d",
            "--rm",
            "--name",
            name,
            "-e",
            f"POSTGRES_PASSWORD={PASSWORD}",
            "-e",
            "POSTGRES_USER=rag",
            "-e",
            "POSTGRES_DB=rag",
            "-p",
            "127.0.0.1::5432",
            IMAGE,
        ],
        check=True,
        capture_output=True,
    )
    try:
        url = f"postgresql://rag:{PASSWORD}@127.0.0.1:{_published_port(name)}/rag"
        _wait_until_ready(url)
        yield url
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)


@pytest.fixture
def live_store(monkeypatch, rag_database_url):
    monkeypatch.setattr(settings, "rag_database_url", rag_database_url)
    monkeypatch.setattr(settings, "rag_top_k", 50)
    monkeypatch.setattr(settings, "rag_embed_dim", 64)
    monkeypatch.setattr(embedding, "build_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(service, "_runtime", None)
    return rag_database_url


def _write_doc(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_the_running_image_passes_the_startup_probe(live_store):
    service.probe()


def test_with_the_store_up_the_agent_registers_the_search_tool(rag_database_url):
    code = (
        "import json\n"
        "from src.agent.tools.registry import TOOLS\n"
        "print(json.dumps(sorted(t.name for t in TOOLS)))\n"
    )
    env = {
        **os.environ,
        "RAG_ENABLED": "true",
        "RAG_DATABASE_URL": rag_database_url,
    }
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=BACKEND,
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
    )

    assert result.returncode == 0, result.stderr[-800:]
    names = json.loads(result.stdout.strip().splitlines()[-1])
    assert "search_documents" in names
    assert len(names) == 12


def test_ingested_markdown_is_found_by_dense_search_with_a_citation(live_store, tmp_path):
    marker = f"aurora{uuid.uuid4().hex[:6]}"
    doc = _write_doc(
        tmp_path,
        "shap-notes.md",
        f"# SHAP\n\nShapley values attribute each prediction to its features. {marker}.",
    )
    service.ingest_file(doc, Scope.global_only())

    text = search_documents.invoke({"query": f"Shapley values features {marker}"})

    assert "mode: dense" in text
    assert "[1] shap-notes.md (chars" in text
    assert marker in text


def test_scope_filter_in_the_real_store_prevents_cross_model_leaks(live_store, tmp_path):
    secret = f"secret{uuid.uuid4().hex[:8]}"
    model_a, model_b = f"model-a-{secret}", f"model-b-{secret}"
    service.ingest_file(
        _write_doc(tmp_path, "a-private.md", f"Private loan data for {secret} only."),
        Scope.for_model(model_a),
    )
    service.ingest_file(
        _write_doc(tmp_path, "shared.md", f"Background on loan data {secret}."),
        Scope.global_only(),
    )

    seen_by_b = search_documents.invoke({"query": f"loan data {secret}", "model_id": model_b})
    seen_by_a = search_documents.invoke({"query": f"loan data {secret}", "model_id": model_a})

    assert "a-private.md" not in seen_by_b
    assert "shared.md" in seen_by_b
    assert "a-private.md" in seen_by_a


def test_reingesting_the_same_file_does_not_duplicate_its_chunks(live_store, tmp_path):
    scope = Scope.for_model(f"model-idem-{uuid.uuid4().hex[:8]}")
    doc = _write_doc(tmp_path, "twice.md", "Counterfactual explanations. " * 40)

    first = service.ingest_file(doc, scope)
    second = service.ingest_file(doc, scope)

    assert second.document_id == first.document_id
    hits = service.runtime().retriever.retrieve("counterfactual", _config(scope))
    own = [chunk for chunk in hits if chunk.document_id == first.document_id]
    assert len(own) == first.chunks


def test_a_models_own_passages_are_found_when_other_models_fill_the_index(
    live_store, tmp_path, monkeypatch
):
    """A model's own passages stay reachable when another model's chunks are nearer the query.

    Passes with and without the iterative HNSW scan at this table size (the planner uses a
    sequential scan), so it guards the behaviour, not the iterative-scan setting itself.
    """
    monkeypatch.setattr(settings, "rag_chunk_size", 60)
    monkeypatch.setattr(settings, "rag_chunk_overlap", 10)
    run = uuid.uuid4().hex[:8]
    crowd, mine = Scope.for_model(f"crowd-{run}"), Scope.for_model(f"mine-{run}")
    service.ingest_file(_write_doc(tmp_path, "crowd.md", "alpha beta gamma delta " * 200), crowd)
    own = service.ingest_file(_write_doc(tmp_path, "mine.md", "zebra quokka narwhal " * 6), mine)

    # The query is closest to the crowd's chunks. top_k is large enough to hold every chunk in
    # scope, so the test checks that the model's own chunks are reachable at all.
    hits = service.runtime().retriever.retrieve(
        "alpha beta gamma delta", RagConfig(scope=mine, top_k=50)
    )

    own_hits = [chunk for chunk in hits if chunk.document_id == own.document_id]
    assert len(own_hits) == own.chunks


def test_a_different_embedding_dimension_is_refused_for_an_existing_index(live_store):
    with pytest.raises(service.RagUnavailable, match="index profile"):
        service.open_store(live_store, vector_size=128, embed_model="other-model")


def _config(scope: Scope):
    return RagConfig(scope=scope, top_k=50)


def test_a_failed_replace_keeps_the_previous_copy_of_the_document(live_store, tmp_path):
    """Ticket #247 doubt: delete-then-insert must not lose the old chunks when the insert fails."""
    from src.rag.core.types import Chunk

    scope = Scope.for_model(f"model-tx-{uuid.uuid4().hex[:8]}")
    doc = _write_doc(tmp_path, "tx.md", "Counterfactual explanations. " * 40)
    first = service.ingest_file(doc, scope)
    store = service.runtime().store
    before = {d.document_id: d.chunks for d in store.list_documents()}

    broken = [
        Chunk(
            chunk_id=f"{first.document_id}-bad",
            document_id=first.document_id,
            text="new text",
            source="tx.md",
            scope=scope.storage_label,
            start=0,
            end=8,
        )
    ]
    import psycopg

    with pytest.raises(psycopg.Error):  # wrong vector dimension: the insert itself fails
        store.replace_document(first.document_id, broken, [[0.1, 0.2]])

    after = {d.document_id: d.chunks for d in store.list_documents()}
    assert after == before
    assert before[first.document_id] == first.chunks


def test_list_and_delete_documents_in_the_real_store(live_store, tmp_path):
    scope = Scope.for_model(f"model-list-{uuid.uuid4().hex[:8]}")
    doc = _write_doc(tmp_path, "listed.md", "Shapley values. " * 30)
    result = service.ingest_file(doc, scope)

    listed = [d for d in service.list_documents() if d.document_id == result.document_id]
    assert [(d.name, d.scope, d.chunks) for d in listed] == [
        ("listed.md", scope.storage_label, result.chunks)
    ]
    assert service.delete_document(result.document_id) is True
    assert all(d.document_id != result.document_id for d in service.list_documents())
    assert service.delete_document(result.document_id) is False


def test_cancel_during_embedding_leaves_no_partial_index_in_the_real_store(live_store, monkeypatch):
    """Cancel through the job route while the embedder is busy: nothing reaches the table."""
    import threading

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.rag import jobs
    from src.rag.api import router

    class BlockingEmbedder(FakeEmbedder):
        def __init__(self) -> None:
            self.started = threading.Event()
            self.release = threading.Event()

        def embed_documents(self, texts):
            self.started.set()
            self.release.wait(timeout=30)
            return super().embed_documents(texts)

    embedder = BlockingEmbedder()
    monkeypatch.setattr(embedding, "build_embedder", lambda: embedder)
    monkeypatch.setattr(settings, "rag_ingest_workers", 1)
    monkeypatch.setattr(jobs, "_manager", None)
    name = f"cancel-{uuid.uuid4().hex[:8]}.md"
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)
    try:
        job = client.post(
            "/rag/uploads",
            files={"file": (name, b"Cancel me while the embedder waits. " * 20, "text/markdown")},
            data={"scope": "global", "confirm": "true"},
        ).json()
        assert embedder.started.wait(timeout=60)

        client.post(f"/rag/jobs/{job['job_id']}/cancel")
        embedder.release.set()

        deadline = time.monotonic() + 60
        while client.get(f"/rag/jobs/{job['job_id']}").json()["status"] != "cancelled":
            assert time.monotonic() < deadline, "job did not stop after cancel"
            time.sleep(0.05)
        assert all(d.name != name for d in service.list_documents())
    finally:
        embedder.release.set()
        if jobs._manager is not None:
            jobs._manager.shutdown()
        monkeypatch.setattr(jobs, "_manager", None)
