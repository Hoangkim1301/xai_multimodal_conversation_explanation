"""The retrieval evaluation entry: requests in, replies out, corpus ingest from stored markdown."""

import json

from rag_fakes import FakeEmbedder, InMemoryStore

from src.rag.core.types import Chunk, DocumentRecord, RagConfig, Scope
from src.rag.plugins.chunking import build_chunker
from src.rag.retrieval_eval import (
    answer,
    chunk_payload,
    config_for,
    ingest_directory,
    serve,
)

MARKED_MD = (
    "<!-- page 1 -->\n\n# Zephyr Handbook\n\nThe zephyr sensor reads humidity.\n\n"
    "<!-- page 2 -->\n\n## 2 Calibration\n\nCalibrate the sensor every 90 days.\n"
)


def _chunk(start, end, section="", scope="eval-x", document_id="doc"):
    return Chunk(
        chunk_id=f"{document_id}-{start}",
        document_id=document_id,
        text="text",
        source="zephyr.md",
        scope=scope,
        start=start,
        end=end,
        section=section,
    )


def test_a_request_becomes_a_config_scoped_to_the_eval_model():
    config = config_for(
        {"query": "q", "scope": "eval-text-structure", "retriever": "hybrid", "top_k": 5}
    )

    assert config == RagConfig(
        scope=Scope.for_model("eval-text-structure"),
        top_k=5,
        retriever="hybrid",
        rrf_k=60,
        reranker="none",
    )
    assert config.scope.labels() == ("global", "eval-text-structure")


def test_the_global_scope_label_means_no_model_scope():
    config = config_for({"query": "q", "scope": "global"})

    assert config.scope.labels() == ("global",)


def test_a_chunk_reports_the_pages_its_offsets_touch():
    start = MARKED_MD.index("Calibrate")
    payload = chunk_payload(_chunk(start, start + 10, section="2 Calibration"), MARKED_MD)

    assert payload["page_start"] == 2 and payload["page_end"] == 2
    assert payload["section"] == "2 Calibration"


def test_a_chunk_of_markdown_without_markers_has_no_pages():
    payload = chunk_payload(_chunk(0, 5), "plain text without markers")

    assert payload["page_start"] is None and payload["page_end"] is None


def test_an_answer_lists_chunks_with_pages_mode_latency_and_allowed_scopes():
    start = MARKED_MD.index("Calibrate")
    chunk = _chunk(start, start + 10, scope="eval-x")

    reply = answer(
        {"query": "calibration", "scope": "eval-x"},
        retrieve=lambda query, config: ([chunk], "dense"),
        document=lambda document_id: DocumentRecord(
            document_id=document_id,
            source="zephyr.md",
            scope="eval-x",
            parser="text",
            chunker="structure",
            markdown=MARKED_MD,
        ),
    )

    assert reply["mode"] == "dense"
    assert reply["allowed_scopes"] == ["global", "eval-x"]
    assert reply["latency_ms"] >= 0
    assert reply["chunks"][0]["page_start"] == 2


def test_a_failing_request_gets_an_error_reply_and_the_next_request_is_still_answered():
    lines = [
        json.dumps({"query": "ok", "scope": "global"}),
        json.dumps({"scope": "global"}),  # no query: the request fails
        json.dumps({"query": "again", "scope": "global"}),
    ]
    written = []

    serve(
        lines,
        written.append,
        retrieve=lambda query, config: ([], "dense"),
        document=lambda document_id: None,
    )

    replies = [json.loads(line) for line in written]
    assert "chunks" in replies[0]
    assert "KeyError" in replies[1]["error"]
    assert "chunks" in replies[2]


def _write(directory, name, text):
    (directory / name).write_text(text, encoding="utf-8")


def _ingest(directory, store, chunker_name, parser_name="text", scope="eval-text-structure"):
    return ingest_directory(
        directory,
        scope_label=scope,
        parser_name=parser_name,
        chunker_name=chunker_name,
        store=store,
        embedder=FakeEmbedder(),
        chunker=build_chunker(chunker_name, chunk_size=200, chunk_overlap=0),
        parser_for=lambda name: None,
    )


def test_a_corpus_is_ingested_under_its_scope_and_a_second_run_skips_it(tmp_path):
    _write(tmp_path, "zephyr.md", MARKED_MD)
    _write(tmp_path, "notes.txt", "Plain notes about the sensor.\n")
    store = InMemoryStore()

    first = _ingest(tmp_path, store, "structure")
    second = _ingest(tmp_path, store, "structure")

    assert first.documents == 2 and first.reparsed == 2 and first.chunks > 0
    assert second.skipped == 2 and second.chunks == 0
    record = store.find("zephyr.md")[0]
    assert record.scope == "eval-text-structure" and record.parser == "text"


def test_changing_the_chunker_rechunks_the_stored_markdown_without_parsing(tmp_path):
    _write(tmp_path, "zephyr.md", MARKED_MD)
    store = InMemoryStore()
    _ingest(tmp_path, store, "structure")

    again = _ingest(tmp_path, store, "fixed")

    assert again.rechunked == 1 and again.reparsed == 0 and again.vlm_calls == 0
    assert store.find("zephyr.md")[0].chunker == "fixed"


def test_each_eval_scope_keeps_its_own_copy_of_the_same_file(tmp_path):
    _write(tmp_path, "zephyr.md", MARKED_MD)
    store = InMemoryStore()

    _ingest(tmp_path, store, "structure", scope="eval-text-structure")
    _ingest(tmp_path, store, "fixed", scope="eval-text-fixed")

    scopes = sorted(record.scope for record in store.find("zephyr.md"))
    assert scopes == ["eval-text-fixed", "eval-text-structure"]
