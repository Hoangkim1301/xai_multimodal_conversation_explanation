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
from urllib.parse import urlsplit, urlunsplit

import pytest
from rag_fakes import FakeEmbedder
from src.config.settings import settings
from src.rag import service
from src.rag.core.ingest import ingest_bytes
from src.rag.core.retrieval import build_retriever
from src.rag.core.types import RagConfig, Scope
from src.rag.plugin import search_documents
from src.rag.plugins import embedding
from src.rag.plugins.chunking import FixedChunker
from src.rag.plugins.pgstore import BM25_INDEX, TSVECTOR_INDEX, PgChunkStore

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
        "print(json.dumps(sorted(t.name for t in TOOLS)), flush=True)\n"
        # The cache warm-up thread may still run; a normal exit can abort it on Linux
        # ("FATAL: exception not rethrown"), so leave without interpreter shutdown.
        "import os\n"
        "os._exit(0)\n"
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


def test_ingested_markdown_is_found_by_dense_search_with_a_citation(
    live_store, tmp_path, monkeypatch
):
    monkeypatch.setattr(settings, "rag_retriever", "dense")
    marker = f"aurora{uuid.uuid4().hex[:6]}"
    doc = _write_doc(
        tmp_path,
        "shap-notes.md",
        f"# SHAP\n\nShapley values attribute each prediction to its features. {marker}.",
    )
    service.ingest_file(doc, Scope.global_only())

    text = search_documents.invoke({"query": f"Shapley values features {marker}"})

    assert "mode: dense" in text
    # The heading "SHAP" is the section of the chunk (RAG_CHUNKER defaults to structure).
    assert "[1] shap-notes.md, section SHAP (chars" in text
    assert marker in text


@pytest.mark.parametrize("arm", ["dense", "tsvector", "bm25", "hybrid"])
def test_scope_filter_in_the_real_store_prevents_cross_model_leaks(
    live_store, tmp_path, monkeypatch, arm
):
    """Every retriever arm applies the scope filter on the real store."""
    monkeypatch.setattr(settings, "rag_retriever", arm)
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

    # The agent searches the global documents only, so a model-scoped document stays out of it.
    seen_by_agent = search_documents.invoke({"query": f"loan data {secret}"})
    assert "shared.md" in seen_by_agent
    assert "a-private.md" not in seen_by_agent

    # The store still filters by scope for the eval configurations, so model scopes stay apart.
    config_b = RagConfig(scope=Scope.for_model(model_b), top_k=10, retriever=arm, rrf_k=60)
    sources_b = [c.source for c in service.retrieve(f"loan data {secret}", config_b)[0]]
    config_a = RagConfig(scope=Scope.for_model(model_a), top_k=10, retriever=arm, rrf_k=60)
    sources_a = [c.source for c in service.retrieve(f"loan data {secret}", config_a)[0]]
    assert "a-private.md" not in sources_b
    assert "shared.md" in sources_b
    assert "a-private.md" in sources_a


def test_the_search_scope_is_the_turn_model_not_the_llm_argument(live_store, tmp_path, monkeypatch):
    """Through the guard: uploads are global, so the agent finds the global document only.

    An LLM-written model_id for another model is ignored, and a model-scoped document (an eval
    scope, never searched by the agent) stays hidden even when it matches the query.
    """
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    from langgraph.prebuilt.tool_node import ToolCallRequest
    from src.agent import middleware as mw
    from src.agent.middleware import XAIToolGuard

    monkeypatch.setattr(settings, "rag_retriever", "bm25")
    secret = f"guard{uuid.uuid4().hex[:8]}"
    owner, other = f"owner-{secret}", f"other-{secret}"
    service.ingest_file(
        _write_doc(tmp_path, "global-only.md", f"Global documents mention {secret}."),
        Scope.global_only(),
    )
    service.ingest_file(
        _write_doc(tmp_path, "model-only.md", f"Model documents mention {secret}."),
        Scope.for_model(owner),
    )
    monkeypatch.setattr(
        mw,
        "resolve_model_for_state",
        lambda state: {"routing_ok": True, "selected_model_id": owner, "routing_reason": ""},
    )
    call = {
        "id": "c1",
        "name": "search_documents",
        "args": {"query": secret, "model_id": other},
        "type": "tool_call",
    }
    messages = [HumanMessage(content="q"), AIMessage(content="", tool_calls=[call])]
    request = ToolCallRequest(
        tool_call=call, tool=search_documents, state={"messages": messages}, runtime=None
    )

    def run_tool(req):
        return ToolMessage(
            content=search_documents.invoke(req.tool_call["args"]),
            tool_call_id="c1",
            name="search_documents",
        )

    result = XAIToolGuard().wrap_tool_call(request, run_tool)

    assert "global-only.md" in result.content
    assert "model-only.md" not in result.content
    assert "mode: bm25" in result.content


@pytest.mark.parametrize("arm", ["tsvector", "bm25", "hybrid"])
def test_keyword_and_hybrid_arms_hide_a_model_scope_from_a_global_search(live_store, tmp_path, arm):
    """A global-only search returns the global passage and never the model's, for every arm."""
    tag = uuid.uuid4().hex[:8]
    service.ingest_file(
        _write_doc(tmp_path, "g.md", f"Global note {tag} about gauges."), Scope.global_only()
    )
    service.ingest_file(
        _write_doc(tmp_path, "m.md", f"Model note {tag} about gauges."),
        Scope.for_model(f"m-{tag}"),
    )
    store = service.runtime().store
    retriever = build_retriever(arm, store=store, embedder=FakeEmbedder())

    hits = retriever.retrieve(f"{tag} gauges", RagConfig(scope=Scope.global_only(), top_k=10))

    # The shared test database holds other tests' global documents, so check this test's two only.
    sources = {c.source for c in hits}
    assert "g.md" in sources
    assert "m.md" not in sources


def test_reingesting_the_same_file_does_not_duplicate_its_chunks(live_store, tmp_path):
    scope = Scope.for_model(f"model-idem-{uuid.uuid4().hex[:8]}")
    doc = _write_doc(tmp_path, "twice.md", "Counterfactual explanations. " * 40)

    first = service.ingest_file(doc, scope)
    second = service.ingest_file(doc, scope)

    assert second.document_id == first.document_id
    hits, _mode = service.retrieve("counterfactual", _config(scope))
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
    hits, _mode = service.retrieve("alpha beta gamma delta", RagConfig(scope=mine, top_k=50))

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
    from sqlalchemy.exc import DBAPIError

    with pytest.raises(DBAPIError):  # wrong vector dimension: the insert itself fails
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


DIM = 64


class TableEmbedder:
    """Fixed vectors for the texts it knows: a controlled stand-in for a semantic model."""

    def __init__(self, table: dict[str, list[float]]) -> None:
        self._table = table

    def _vector(self, text: str) -> list[float]:
        return self._table[text] + [0.0] * (DIM - len(self._table[text]))

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]


def _fresh_database_url(rag_database_url: str) -> str:
    """A new, empty database on the shared test container, so the test owns every row."""
    import psycopg

    name = f"rag_{uuid.uuid4().hex[:10]}"
    with psycopg.connect(rag_database_url, autocommit=True) as conn:
        conn.execute(f'CREATE DATABASE "{name}"')
    return urlunsplit(urlsplit(rag_database_url)._replace(path=f"/{name}"))


def _open_fresh_store(url: str) -> PgChunkStore:
    return PgChunkStore.open(url, vector_size=DIM, embed_model="table")


def _index_names(url: str) -> set[str]:
    import psycopg

    with psycopg.connect(url) as conn:
        rows = conn.execute("SELECT indexname FROM pg_indexes WHERE tablename = 'rag_chunks'")
        return {name for (name,) in rows.fetchall()}


# A query whose dense and BM25 rankings disagree, so only the fusion puts the right chunk first.
# Dense (cosine to the query vector e0): sem 1.0, both 0.8, fillers 0.7 to 0.5, kw 0.0 (rank 6).
# BM25 for the query word zqxv: kw (short, one hit) first, both second; fillers do not match.
# RRF with k=60: both = 2/62 = 0.03226 beats kw = 1/66 + 1/61 = 0.03154 and sem = 1/61.
HYBRID_TEXTS = {
    "sem.md": ("the instrument reading stays steady over time", [1.0, 0.0]),
    "both.md": ("zqxv reading taken across many long sensor sessions today", [0.8, 0.6]),
    "kw.md": ("zqxv calibration", [0.0, 1.0]),
    "f1.md": ("unrelated filler one", [0.7, 0.714]),
    "f2.md": ("unrelated filler two", [0.6, 0.8]),
    "f3.md": ("unrelated filler three", [0.5, 0.866]),
}
HYBRID_QUERY = "zqxv"


def _hybrid_store(rag_database_url: str) -> tuple[PgChunkStore, TableEmbedder]:
    table = {text: vector for text, vector in HYBRID_TEXTS.values()}
    table[HYBRID_QUERY] = [1.0, 0.0]
    embedder = TableEmbedder(table)
    store = _open_fresh_store(_fresh_database_url(rag_database_url))
    chunker = FixedChunker(chunk_size=1000, chunk_overlap=0)
    for source, (text, _vector) in HYBRID_TEXTS.items():
        ingest_bytes(
            source=source,
            content=text.encode(),
            scope=Scope.global_only(),
            chunker=chunker,
            embedder=embedder,
            store=store,
        )
    return store, embedder


def test_hybrid_finds_the_chunk_that_neither_single_arm_ranks_first(rag_database_url):
    store, embedder = _hybrid_store(rag_database_url)
    config = RagConfig(scope=Scope.global_only(), top_k=1)

    def top(arm: str) -> str:
        retriever = build_retriever(arm, store=store, embedder=embedder)
        [chunk] = retriever.retrieve(HYBRID_QUERY, config)
        return chunk.source

    assert top("dense") == "sem.md"
    assert top("bm25") == "kw.md"
    assert top("hybrid") == "both.md"


def test_tsvector_matches_a_chunk_on_any_query_word(rag_database_url):
    store, embedder = _hybrid_store(rag_database_url)
    config = RagConfig(scope=Scope.global_only(), top_k=10)

    hits = build_retriever("tsvector", store=store, embedder=embedder).retrieve(
        "zqxv unknownword", config
    )

    assert {chunk.source for chunk in hits} == {"both.md", "kw.md"}


def test_without_an_embedder_the_tool_runs_keyword_search_on_the_real_store(
    live_store, tmp_path, monkeypatch
):
    tag = f"fallback{uuid.uuid4().hex[:8]}"
    service.ingest_file(
        _write_doc(tmp_path, "keyword-only.md", f"A passage about {tag}."), Scope.global_only()
    )
    monkeypatch.setattr(embedding, "build_embedder", lambda: None)
    monkeypatch.setattr(settings, "rag_retriever", "hybrid")
    monkeypatch.setattr(service, "_runtime", None)

    text = search_documents.invoke({"query": tag})

    assert "mode: bm25 (no embedder)" in text
    assert "keyword-only.md" in text


def test_the_keyword_indexes_are_created_on_open_and_reopening_is_harmless(rag_database_url):
    url = _fresh_database_url(rag_database_url)

    _open_fresh_store(url)
    _open_fresh_store(url)

    assert {BM25_INDEX, TSVECTOR_INDEX} <= _index_names(url)


def test_the_keyword_indexes_are_added_to_a_table_that_lacks_them(rag_database_url):
    """A table made before the keyword indexes existed gets them on the next open."""
    import psycopg

    url = _fresh_database_url(rag_database_url)
    _open_fresh_store(url)
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute(f"DROP INDEX {BM25_INDEX}")
        conn.execute(f"DROP INDEX {TSVECTOR_INDEX}")
    assert not ({BM25_INDEX, TSVECTOR_INDEX} & _index_names(url))

    _open_fresh_store(url)

    assert {BM25_INDEX, TSVECTOR_INDEX} <= _index_names(url)


async def test_open_write_and_every_search_arm_run_inside_a_running_loop_with_blockbuster(
    rag_database_url,
):
    """Regression for #258: ``langgraph dev`` runs the agent on an event loop with blockbuster on.

    Any blocking call on that loop (os.getcwd in asyncpg's connect, for example) raises
    ``BlockingError``. The store must open, write and search there without ``--allow-blocking``.
    """
    from blockbuster import blockbuster_ctx

    url = _fresh_database_url(rag_database_url)
    embedder = TableEmbedder(
        {text: vector for text, vector in HYBRID_TEXTS.values()} | {HYBRID_QUERY: [1.0, 0.0]}
    )
    config = RagConfig(scope=Scope.global_only(), top_k=3)
    with blockbuster_ctx():
        store = _open_fresh_store(url)
        chunker = FixedChunker(chunk_size=1000, chunk_overlap=0)
        for source, (text, _vector) in HYBRID_TEXTS.items():
            ingest_bytes(
                source=source,
                content=text.encode(),
                scope=Scope.global_only(),
                chunker=chunker,
                embedder=embedder,
                store=store,
            )
        for arm in ("dense", "bm25", "tsvector", "hybrid"):
            retriever = build_retriever(arm, store=store, embedder=embedder)
            assert retriever.retrieve(HYBRID_QUERY, config), arm


def test_a_table_created_by_the_old_langchain_postgres_store_still_opens_and_searches(
    rag_database_url,
):
    """Databases written before #258 (the langchain_postgres v2 schema) keep working unchanged."""
    import psycopg
    from psycopg import sql

    url = _fresh_database_url(rag_database_url)
    vector = [1.0] + [0.0] * (DIM - 1)
    with psycopg.connect(url, autocommit=True) as conn:
        # The statements langchain_postgres' init_vectorstore_table and HNSWIndex ran.
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute(
            'CREATE TABLE "public"."rag_chunks"("chunk_id" TEXT PRIMARY KEY, '
            '"content" TEXT NOT NULL, "embedding" vector(64) NOT NULL, '
            '"scope" TEXT NOT NULL, "document_id" TEXT NOT NULL, "langchain_metadata" JSON);'
        )
        conn.execute(
            sql.SQL("COMMENT ON TABLE rag_chunks IS {}").format(
                sql.Literal("embed_model=table;dim=64")
            )
        )
        conn.execute(
            'CREATE INDEX "rag_chunks_langchainvectorindex" ON "public"."rag_chunks" '
            "USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);"
        )
        conn.execute(
            "INSERT INTO rag_chunks (chunk_id, content, embedding, scope, document_id, "
            "langchain_metadata) VALUES (%s, %s, %s::vector, %s, %s, %s::json)",
            (
                "old-1",
                "legacy passage about heaters",
                "[" + ",".join(str(x) for x in vector) + "]",
                "global",
                "doc-old",
                json.dumps({"source": "old.md", "start": 0, "end": 29, "section": "Heat"}),
            ),
        )

    store = PgChunkStore.open(url, vector_size=DIM, embed_model="table")

    [dense] = store.dense_search(vector, ("global",), 5)
    [keyword] = store.keyword_search("heaters", ("global",), 5, "tsvector")
    [bm25] = store.keyword_search("heaters", ("global",), 5, "bm25")
    for chunk in (dense, keyword, bm25):
        assert (chunk.chunk_id, chunk.source, chunk.section) == ("old-1", "old.md", "Heat")
    assert {BM25_INDEX, TSVECTOR_INDEX, "rag_chunks_langchainvectorindex"} <= _index_names(url)


def test_documents_are_stored_without_a_model_and_a_later_model_is_accepted(
    rag_database_url, tmp_path, monkeypatch
):
    """Keyword-only ingest writes no vector, so a model chosen later can still take the index."""
    url = _fresh_database_url(rag_database_url)
    monkeypatch.setattr(settings, "rag_database_url", url)
    monkeypatch.setattr(settings, "rag_embed_dim", 64)
    monkeypatch.setattr(settings, "rag_embed_model", "")
    monkeypatch.setattr(settings, "rag_retriever", "hybrid")
    monkeypatch.setattr(service, "_runtime", None)

    service.ingest_file(
        _write_doc(tmp_path, "no-model.md", "A passage about zebrafish."), Scope.global_only()
    )
    assert "no-model.md" in search_documents.invoke({"query": "zebrafish"})

    monkeypatch.setattr(settings, "rag_embed_model", "later-model")
    monkeypatch.setattr(embedding, "build_embedder", lambda: FakeEmbedder())
    service.ingest_file(
        _write_doc(tmp_path, "with-model.md", "A passage about penguins."), Scope.global_only()
    )
    assert "no-model.md" in search_documents.invoke({"query": "zebrafish"})

    monkeypatch.setattr(settings, "rag_embed_model", "another-model")
    with pytest.raises(service.RagUnavailable, match="Delete the documents"):
        service.runtime()
