"""MMDocRAG (issue #260, phase A): loader, seeded budgeted sample, questions file, zip extract.

No network: the download is tested with an injected stream, the archive with a tiny local zip.
"""

import dataclasses
import hashlib
import io
import json
import zipfile

import pytest
import yaml

from langfuse_eval.rag_retrieval.metrics import GoldSpan, RetrievedChunk, span_matches
from langfuse_eval.rag_retrieval.mmdocrag import (
    CORPUS_PAGES,
    CORPUS_VLM_SECONDS,
    GoldQuote,
    MMDocFormatError,
    Record,
    Sample,
    extract_pdfs,
    fetch_file,
    gold_pages,
    load_records,
    pdf_page_count,
    question_entry,
    retrieval_type,
    select_sample,
    vlm_seconds,
    write_questions,
)
from langfuse_eval.rag_retrieval.questions import load_questions


def _quote(quote_id, kind, page_id, text="some text"):
    return {"quote_id": quote_id, "type": kind, "text": text, "page_id": page_id, "layout_id": 1}


def _row(q_id, doc, gold, *, text_quotes=None, img_quotes=None, question=None):
    return {
        "q_id": q_id,
        "doc_name": doc,
        "domain": "Academic paper",
        "question": question or f"Question number {q_id}?",
        "evidence_modality_type": ["text"],
        "question_type": "Descriptive",
        "text_quotes": text_quotes
        if text_quotes is not None
        else [_quote("text1", "text", 3, "Zeta is 4.2 percent.")],
        "img_quotes": img_quotes or [],
        "gold_quotes": gold,
        "answer_short": "4.2",
        "answer_interleaved": "4.2",
        "old_id": q_id,
    }


def _write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def tiny_jsonl(tmp_path):
    rows = [
        _row(0, "report-a", ["text1"]),
        _row(
            1,
            "report-a",
            ["table2", "text1"],
            text_quotes=[
                _quote("text1", "text", 4, "Alpha beta."),
                _quote("table2", "table", 3, "| a | b |"),
            ],
        ),
        _row(
            2,
            "paper-b",
            ["image1", "text2"],
            text_quotes=[_quote("text2", "text", 1, "Gamma.")],
            img_quotes=[_quote("image1", "image", 1)],
        ),
    ]
    return _write_jsonl(tmp_path / "evaluation.jsonl", rows)


def test_loader_reads_gold_quotes_with_their_pages(tiny_jsonl):
    records = load_records(tiny_jsonl)

    assert [r.q_id for r in records] == [0, 1, 2]
    assert records[1].doc_name == "report-a"
    assert [(g.quote_id, g.kind, g.page_id) for g in records[1].gold] == [
        ("table2", "table", 3),
        ("text1", "text", 4),
    ]


def test_raw_line_separators_inside_a_row_do_not_split_it(tmp_path):
    row = _row(5, "report-a", ["text1"], text_quotes=[_quote("text1", "text", 0, "a b\x0cc")])
    path = tmp_path / "raw.jsonl"
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")

    records = load_records(path)

    assert [r.q_id for r in records] == [5]
    assert records[0].gold[0].text == "a b\x0cc"


def test_gold_quote_missing_from_the_quotes_is_refused(tmp_path):
    bad = _row(7, "report-a", ["text9"])
    path = _write_jsonl(tmp_path / "bad.jsonl", [bad])

    with pytest.raises(MMDocFormatError, match="text9"):
        load_records(path)


def test_gold_quote_without_page_is_refused(tmp_path):
    bad = _row(8, "report-a", ["text1"], text_quotes=[_quote("text1", "text", None)])
    path = _write_jsonl(tmp_path / "bad.jsonl", [bad])

    with pytest.raises(MMDocFormatError, match="page"):
        load_records(path)


def test_gold_pages_are_distinct_sorted_and_one_based():
    record = Record(
        q_id=1,
        doc_name="report-a",
        question="q?",
        question_type="Descriptive",
        gold=(
            _gold("image1", "image", 5),
            _gold("text2", "text", 2),
            _gold("text3", "text", 5),
        ),
        answer_short="x",
    )

    assert gold_pages(record) == [3, 6]


def test_page_id_zero_is_the_first_pdf_page():
    assert gold_pages(_record(gold=(_gold("text1", "text", 0),))) == [1]


def test_question_type_is_table_when_a_gold_quote_is_a_table():
    record = _record(gold=(_gold("table1", "table", 9), _gold("text1", "text", 1)))

    assert retrieval_type(record) == "table"


def test_question_type_is_multi_section_when_gold_spans_two_pages():
    record = _record(gold=(_gold("text1", "text", 1), _gold("image2", "image", 4)))

    assert retrieval_type(record) == "multi_section"


def test_question_type_is_factual_for_one_text_or_figure_page():
    assert retrieval_type(_record(gold=(_gold("text1", "text", 3),))) == "factual"
    assert retrieval_type(_record(gold=(_gold("image1", "image", 3),))) == "factual"


def test_question_entry_has_one_span_per_gold_page_on_the_pdf_file():
    entry = question_entry(_record(gold=(_gold("text1", "text", 1), _gold("image1", "image", 1))))

    assert entry["id"] == "mmdoc-0001"
    assert entry["gold"] == [{"document": "report-a.pdf", "page_start": 2, "page_end": 2}]
    assert entry["type"] == "factual"
    assert entry["verified"] is False
    assert entry["drafted_by"] == "mmdocrag-gold"


def test_question_entry_carries_the_benchmark_short_answer_as_reference():
    record = dataclasses.replace(
        _record(gold=(_gold("text1", "text", 1),)), answer_short="['46', '27', '64']"
    )

    entry = question_entry(record)

    assert entry["reference"] == "['46', '27', '64']"


def test_reference_is_none_when_the_benchmark_has_no_short_answer():
    record = dataclasses.replace(_record(gold=(_gold("text1", "text", 1),)), answer_short="  ")

    entry = question_entry(record)

    assert entry["reference"] is None


def test_written_questions_keep_the_reference_when_they_are_loaded(tmp_path):
    record = dataclasses.replace(_record(gold=(_gold("text1", "text", 1),)), answer_short="Alpha")
    path = write_questions([question_entry(record)], tmp_path / "questions.yaml")

    (question,) = load_questions(path)

    assert question.reference == "Alpha"


def test_evidence_quotes_come_only_from_text_gold_quotes():
    record = _record(
        gold=(_gold("text1", "text", 1, "Plain evidence."), _gold("image1", "image", 2, "x"))
    )

    entry = question_entry(record)

    assert entry["evidence"] == [{"document": "report-a.pdf", "quote": "Plain evidence."}]


def test_written_questions_pass_the_retrieval_question_schema(tmp_path):
    records = [
        _record(q_id=3, gold=(_gold("text1", "text", 2),)),
        _record(q_id=4, doc="paper-b", gold=(_gold("table1", "table", 1),)),
    ]
    path = tmp_path / "questions.yaml"

    write_questions([question_entry(r) for r in records], path)

    loaded = load_questions(path)
    assert [q.id for q in loaded] == ["mmdoc-0003", "mmdoc-0004"]
    assert loaded[1].type == "table"
    assert yaml.safe_load(path.read_text(encoding="utf-8"))["questions"][0]["verified"] is False


def test_gold_span_matches_a_chunk_that_covers_its_pdf_page():
    record = _record(gold=(_gold("text1", "text", 4),))  # page_id 4 is PDF page 5
    span = question_entry(record)["gold"][0]
    gold = GoldSpan(
        document=span["document"], page_start=span["page_start"], page_end=span["page_end"]
    )
    chunk_covering_5 = RetrievedChunk(source="report-a.pdf", page_start=4, page_end=5)
    chunk_on_6 = RetrievedChunk(source="report-a.pdf", page_start=6, page_end=6)
    chunk_other_doc = RetrievedChunk(source="paper-b.pdf", page_start=5, page_end=5)

    assert span_matches(chunk_covering_5, gold)
    assert not span_matches(chunk_on_6, gold)
    assert not span_matches(chunk_other_doc, gold)


def test_vlm_estimate_is_the_corpus_rate_times_pages():
    assert CORPUS_PAGES == 178
    assert CORPUS_VLM_SECONDS == 3538
    assert vlm_seconds(178) == pytest.approx(3538)
    assert vlm_seconds(100) == pytest.approx(3538 * 100 / 178)


def test_sample_is_reproducible_for_a_seed_and_differs_for_another():
    records = [
        _record(q_id=i, doc=f"doc-{i % 7}", gold=(_gold("text1", "text", 1),)) for i in range(60)
    ]
    pages = {f"doc-{i}": 5 for i in range(7)}

    first = select_sample(
        records, pages.__getitem__, seed=260, max_questions=20, budget_seconds=1e9
    )
    again = select_sample(
        records, pages.__getitem__, seed=260, max_questions=20, budget_seconds=1e9
    )
    other = select_sample(
        records, pages.__getitem__, seed=261, max_questions=20, budget_seconds=1e9
    )

    assert [r.q_id for r in first.records] == [r.q_id for r in again.records]
    assert [r.q_id for r in first.records] != [r.q_id for r in other.records]
    assert len(first.records) == 20


def test_sample_stays_within_the_page_budget_and_reports_its_documents():
    records = [
        _record(q_id=i, doc=f"doc-{i}", gold=(_gold("text1", "text", 1),)) for i in range(10)
    ]
    counts = {f"doc-{i}": 30 for i in range(10)}
    budget = vlm_seconds(90)  # room for exactly three 30-page documents

    sample = select_sample(
        records, counts.__getitem__, seed=260, max_questions=100, budget_seconds=budget
    )

    assert isinstance(sample, Sample)
    assert len(sample.documents) == 3
    assert sample.pages == 90
    assert sample.seconds <= budget + 1e-6
    assert sample.seconds == pytest.approx(vlm_seconds(90))
    assert {r.doc_name for r in sample.records} == set(sample.documents)


def test_sample_skips_a_document_that_does_not_fit_whichever_comes_first():
    records = [
        _record(q_id=1, doc="big", gold=(_gold("text1", "text", 1),)),
        _record(q_id=2, doc="small", gold=(_gold("text1", "text", 1),)),
    ]
    counts = {"big": 200, "small": 5}

    for seed in range(20):
        sample = select_sample(
            records, counts.__getitem__, seed=seed, max_questions=2, budget_seconds=vlm_seconds(50)
        )
        assert sample.documents == ("small",)
        assert [r.q_id for r in sample.records] == [2]


def test_sample_caps_the_number_of_questions():
    records = [_record(q_id=i, doc="one", gold=(_gold("text1", "text", 1),)) for i in range(30)]

    sample = select_sample(
        records, {"one": 4}.__getitem__, seed=1, max_questions=10, budget_seconds=1e9
    )

    assert len(sample.records) == 10


def test_pdf_page_count_reads_the_page_tree():
    assert pdf_page_count(_pdf_bytes(3)) == 3


def test_sample_command_writes_questions_pdfs_and_manifest_and_reduces_to_the_budget(tmp_path):
    from langfuse_eval.cli import main

    raw = tmp_path / "raw"
    raw.mkdir()
    rows = [
        _row(0, "doc-a", ["text1"]),
        _row(1, "doc-a", ["text1"]),
        _row(2, "doc-b", ["text1"]),
    ]
    _write_jsonl(raw / "evaluation_15.jsonl", rows)
    with zipfile.ZipFile(raw / "doc_pdfs.zip", "w") as zf:
        zf.writestr("doc_pdfs/doc-a.pdf", _pdf_bytes(2))
        zf.writestr("doc_pdfs/doc-b.pdf", _pdf_bytes(2))
    data = tmp_path
    # One minute holds 3 pages at the corpus rate, so only one two-page document fits.
    code = main(
        [
            "mmdocrag",
            "sample",
            "--data-dir",
            str(data),
            "--budget-minutes",
            "1",
            "--max-questions",
            "100",
        ]
    )

    assert code == 0
    manifest = json.loads((data / "sample.json").read_text(encoding="utf-8"))
    assert manifest["pages"] == 2
    assert len(manifest["documents"]) == 1
    document = next(iter(manifest["documents"]))
    assert sorted(p.name for p in (data / "pdfs").iterdir()) == [document + ".pdf"]
    questions = load_questions(data / "questions.yaml")
    assert questions and all(q.gold[0].document == document + ".pdf" for q in questions)
    assert len(questions) == manifest["questions"]


def test_extract_takes_only_the_named_pdfs_and_refuses_path_tricks(tmp_path):
    archive = tmp_path / "doc_pdfs.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("doc_pdfs/report-a.pdf", _pdf_bytes(2))
        zf.writestr("doc_pdfs/paper-b.pdf", _pdf_bytes(1))
        zf.writestr("doc_pdfs/unused.pdf", _pdf_bytes(1))
        zf.writestr("../escape.pdf", _pdf_bytes(1))
    out = tmp_path / "pdfs"

    written = extract_pdfs(archive, ["report-a.pdf"], out)

    assert [p.name for p in written] == ["report-a.pdf"]
    assert sorted(p.name for p in out.iterdir()) == ["report-a.pdf"]
    assert not (tmp_path / "escape.pdf").exists()


def test_extract_fails_when_a_named_pdf_is_missing(tmp_path):
    archive = tmp_path / "doc_pdfs.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("doc_pdfs/paper-b.pdf", _pdf_bytes(1))

    with pytest.raises(MMDocFormatError, match="report-a.pdf"):
        extract_pdfs(archive, ["report-a.pdf"], tmp_path / "pdfs")


def test_fetch_keeps_a_file_whose_pinned_hash_matches(tmp_path):
    payload = b"benchmark rows\n"
    digest = hashlib.sha256(payload).hexdigest()
    calls = []

    def stream(url, target):
        calls.append(url)
        target.write_bytes(payload)

    first = fetch_file("x.jsonl", tmp_path, pins={"x.jsonl": (digest, len(payload))}, stream=stream)
    second = fetch_file(
        "x.jsonl", tmp_path, pins={"x.jsonl": (digest, len(payload))}, stream=stream
    )

    assert first == second == tmp_path / "x.jsonl"
    assert len(calls) == 1
    assert first.read_bytes() == payload


def test_fetch_refuses_a_download_that_does_not_match_its_pin(tmp_path):
    def stream(url, target):
        target.write_bytes(b"tampered")

    with pytest.raises(MMDocFormatError, match="sha256"):
        fetch_file("x.jsonl", tmp_path, pins={"x.jsonl": ("0" * 64, 8)}, stream=stream)
    assert not (tmp_path / "x.jsonl").exists()


def _gold(quote_id, kind, page_id, text="quote text"):
    return GoldQuote(quote_id=quote_id, kind=kind, text=text, page_id=page_id)


def _record(*, q_id=1, doc="report-a", gold=()):
    return Record(
        q_id=q_id,
        doc_name=doc,
        question=f"Question {q_id}?",
        question_type="Descriptive",
        gold=tuple(gold),
        answer_short="x",
    )


def _pdf_bytes(pages):
    """A minimal valid PDF with ``pages`` empty pages (page tree only, no content)."""
    buffer = io.BytesIO()
    kids = " ".join(f"{3 + i} 0 R" for i in range(pages))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {pages} >>",
    ]
    objects += ["<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>"] * pages
    buffer.write(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(buffer.tell())
        buffer.write(f"{number} 0 obj\n{body}\nendobj\n".encode())
    xref = buffer.tell()
    buffer.write(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for offset in offsets:
        buffer.write(f"{offset:010d} 00000 n \n".encode())
    buffer.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    return buffer.getvalue()
