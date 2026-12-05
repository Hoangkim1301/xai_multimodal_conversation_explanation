"""The retrieval corpus manifest: schema, fetch with sha256 checks, and hash recording."""

import hashlib

import pytest
from pydantic import ValidationError

from langfuse_eval.rag_retrieval.corpus import (
    CORPUS_FILE,
    CorpusError,
    load_corpus,
    record_hashes,
    sha256_of,
)
from langfuse_eval.rag_retrieval.corpus import (
    fetch_corpus as run_fetch,
)

PDF_BYTES = b"%PDF-1.4\n% fake pdf body for the tests\n%%EOF\n"


def _entry(**overrides):
    entry = {
        "id": "shap",
        "file": "shap.pdf",
        "role": "related",
        "title": "A Unified Approach",
        "authors": ["Scott Lundberg"],
        "venue": "NeurIPS 2017",
        "source": "arxiv",
        "arxiv_id": "1705.07874",
        "arxiv_version": "v2",
        "sha256": None,
    }
    entry.update(overrides)
    return entry


def _corpus_file(tmp_path, entries):
    import yaml

    path = tmp_path / "corpus.yaml"
    path.write_text(
        yaml.safe_dump({"schema_version": 1, "documents": entries}, sort_keys=False),
        encoding="utf-8",
    )
    return path


def test_the_committed_manifest_lists_the_subject_paper_and_related_papers():
    corpus = load_corpus(CORPUS_FILE)

    ids = [doc.id for doc in corpus.documents]
    assert len(ids) == len(set(ids))
    assert len(corpus.documents) == 11
    assert [doc.id for doc in corpus.documents if doc.role == "subject"] == ["simxai"]
    assert {"shap", "lime", "gradcam", "dice", "gefa", "vcece"} <= set(ids)
    assert all(doc.file.endswith(".pdf") for doc in corpus.documents)


def test_an_arxiv_entry_needs_an_id_and_a_pinned_version(tmp_path):
    path = _corpus_file(tmp_path, [_entry(arxiv_version=None)])

    with pytest.raises(ValidationError):
        load_corpus(path)


def test_a_local_entry_needs_the_local_file_name(tmp_path):
    path = _corpus_file(tmp_path, [_entry(source="local", arxiv_id=None, arxiv_version=None)])

    with pytest.raises(ValidationError):
        load_corpus(path)


def test_duplicate_document_ids_are_refused(tmp_path):
    path = _corpus_file(tmp_path, [_entry(), _entry(file="other.pdf")])

    with pytest.raises(ValidationError):
        load_corpus(path)


def test_fetch_downloads_into_the_pdf_directory_and_reports_the_hash(tmp_path):
    corpus = load_corpus(_corpus_file(tmp_path, [_entry()]))
    urls = []

    def download(url):
        urls.append(url)
        return PDF_BYTES

    results = run_fetch(corpus, tmp_path / "pdf", download=download)

    assert urls == ["https://arxiv.org/pdf/1705.07874v2"]
    assert results[0].status == "downloaded"
    assert results[0].sha256 == hashlib.sha256(PDF_BYTES).hexdigest()
    assert (tmp_path / "pdf" / "shap.pdf").read_bytes() == PDF_BYTES


def test_a_present_file_with_the_pinned_hash_is_not_downloaded_again(tmp_path):
    digest = hashlib.sha256(PDF_BYTES).hexdigest()
    corpus = load_corpus(_corpus_file(tmp_path, [_entry(sha256=digest)]))
    pdf_dir = tmp_path / "pdf"
    pdf_dir.mkdir()
    (pdf_dir / "shap.pdf").write_bytes(PDF_BYTES)

    def download(url):  # pragma: no cover - must not be reached
        raise AssertionError("downloaded a file that was already present")

    results = run_fetch(corpus, pdf_dir, download=download)

    assert results[0].status == "present"


def test_a_download_that_does_not_match_the_pinned_hash_is_refused(tmp_path):
    corpus = load_corpus(_corpus_file(tmp_path, [_entry(sha256="0" * 64)]))

    with pytest.raises(CorpusError, match="sha256"):
        run_fetch(corpus, tmp_path / "pdf", download=lambda url: PDF_BYTES)
    assert not (tmp_path / "pdf" / "shap.pdf").exists()


def test_a_download_that_is_not_a_pdf_is_refused(tmp_path):
    corpus = load_corpus(_corpus_file(tmp_path, [_entry()]))

    with pytest.raises(CorpusError, match="not a PDF"):
        run_fetch(corpus, tmp_path / "pdf", download=lambda url: b"<html>403</html>")


def test_a_local_entry_is_copied_from_the_local_directory(tmp_path):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    (source_dir / "paper (4).pdf").write_bytes(PDF_BYTES)
    entry = _entry(id="simxai", file="simxai.pdf", source="local", arxiv_id=None)
    entry.update(arxiv_version=None, local_name="paper (4).pdf")
    corpus = load_corpus(_corpus_file(tmp_path, [entry]))

    def download(url):  # pragma: no cover - a local entry never downloads
        raise AssertionError("downloaded a local entry")

    results = run_fetch(corpus, tmp_path / "pdf", local_dir=source_dir, download=download)

    assert results[0].status == "copied"
    assert (tmp_path / "pdf" / "simxai.pdf").read_bytes() == PDF_BYTES


def test_a_local_entry_without_its_file_is_an_error(tmp_path):
    entry = _entry(id="simxai", file="simxai.pdf", source="local", arxiv_id=None)
    entry.update(arxiv_version=None, local_name="missing.pdf")
    corpus = load_corpus(_corpus_file(tmp_path, [entry]))

    with pytest.raises(CorpusError, match="missing.pdf"):
        run_fetch(corpus, tmp_path / "pdf", local_dir=tmp_path, download=lambda url: b"")


def test_record_hashes_fills_only_the_named_entries(tmp_path):
    path = _corpus_file(tmp_path, [_entry(), _entry(id="lime", file="lime.pdf")])

    record_hashes(path, {"lime": "a" * 64})

    corpus = load_corpus(path)
    assert corpus.documents[0].sha256 is None
    assert corpus.documents[1].sha256 == "a" * 64


def test_sha256_of_reads_the_whole_file(tmp_path):
    path = tmp_path / "x.pdf"
    path.write_bytes(PDF_BYTES * 1000)

    assert sha256_of(path) == hashlib.sha256(PDF_BYTES * 1000).hexdigest()
