"""MMDocRAG, the public document-QA benchmark, as a retrieval question set (issue #260, phase A).

MMDocRAG (Dong et al., 2025, arXiv 2505.16470; dataset ``MMDocIR/MMDocRAG`` on Hugging Face,
Apache-2.0) pairs questions with long PDF documents. A row names its document (``doc_name``, the
PDF file stem) and its gold quotes (``gold_quotes``, ids into ``text_quotes`` and ``img_quotes``);
every quote carries the ``page_id`` it sits on. That is enough for the page-span gold of
``rag_retrieval/questions.py``, so the existing span matching scores the chunks unchanged.

The sample is a seeded permutation of the questions, accepted greedily while the VLM page budget
holds. Only the PDFs the accepted questions need are extracted. Nothing here is committed: the
downloads, PDFs and the questions file live in ``rag_retrieval/mmdocrag-data/`` (git-ignored).
"""

from __future__ import annotations

import io
import json
import math
import random
import ssl
import zipfile
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import httpx
import yaml

from langfuse_eval.rag_retrieval.corpus import sha256_of
from langfuse_eval.rag_retrieval.questions import PACKAGE_ROOT, load_questions

REPO_ID = "MMDocIR/MMDocRAG"
BASE_URL = f"https://huggingface.co/datasets/{REPO_ID}/resolve/main/"
QA_FILE = "evaluation_15.jsonl"
PDF_ARCHIVE = "doc_pdfs.zip"
"""Pinned (sha256, byte size) of each download, as listed by the Hugging Face tree API."""
PINS: dict[str, tuple[str, int]] = {
    QA_FILE: ("9a79a391c27556f873674952bfbdf847134621f1e8b3417d8ce2211318b5f438", 23933992),
    PDF_ARCHIVE: ("81ada23051994a7e01a778c42ede6ea4fa19b540a3644e0b772703cd7e6d1d8f", 1051966358),
}

DATA_DIR = PACKAGE_ROOT / "rag_retrieval" / "mmdocrag-data"
DATASET_NAME = "simxai/rag-retrieval-mmdocrag"
SCOPE = "eval-mmdocrag-vlm-structure"
DRAFTED_BY = "mmdocrag-gold"

SAMPLE_SEED = 260
MAX_QUESTIONS = 100
MIN_QUESTIONS = 50
BUDGET_SECONDS = 60 * 60

CORPUS_VLM_SECONDS = 3538
"""Wall time of the VLM ingest of the 11-document retrieval corpus (ablation section 4, #255)."""
CORPUS_PAGES = 178
"""Pages of that corpus as ingested: 9 arXiv papers (160 pages after trimming sanity_checks
from 30 to the 25-page cap) plus the 18-page SIMXAI paper."""
SECONDS_PER_PAGE = CORPUS_VLM_SECONDS / CORPUS_PAGES

_PDF_MAGIC = b"%PDF"
_USER_AGENT = "simxai-langfuse-eval/0.1 (MMDocRAG sample, retrieval evaluation)"


class MMDocFormatError(ValueError):
    """A row, archive or download does not have the shape or hash this module expects."""


@dataclass(frozen=True)
class GoldQuote:
    quote_id: str
    kind: str
    text: str
    page_id: int
    """0-based page of the dataset; use ``pdf_page`` for the PDF page number."""


@dataclass(frozen=True)
class Record:
    q_id: int
    doc_name: str
    question: str
    question_type: str
    """MMDocRAG's own reasoning type (Comparative, Descriptive, ...). Not the retrieval type."""
    gold: tuple[GoldQuote, ...]
    answer_short: str


@dataclass(frozen=True)
class Sample:
    records: tuple[Record, ...]
    page_counts: Mapping[str, int]
    """Document stems (no ``.pdf``) whose PDFs the sample needs, with their page counts."""
    seconds: float

    @property
    def documents(self) -> tuple[str, ...]:
        return tuple(sorted(self.page_counts))

    @property
    def pages(self) -> int:
        return sum(self.page_counts.values())


# ----- rows -----------------------------------------------------------------------------------


def pdf_page(page_id: int) -> int:
    """The 1-based PDF page of a quote's ``page_id``.

    ``page_id`` is 0-based. Checked on the PDFs: 47 of 64 sampled text quotes (documents of at most
    30 pages) sit on the page at index ``page_id``, none on index ``page_id - 1``; every gold
    ``page_id`` is below its document's page count. The VLM parse numbers its markers from 1.
    """
    return page_id + 1


def parse_record(raw: Mapping[str, Any], line: int) -> Record:
    try:
        q_id = int(raw["q_id"])
        doc_name = str(raw["doc_name"]).strip()
        question = str(raw["question"]).strip()
    except (KeyError, TypeError, ValueError) as exc:
        raise MMDocFormatError(f"line {line}: missing or invalid field ({exc})") from exc
    if not doc_name or not question:
        raise MMDocFormatError(f"line {line}: empty document name or question")

    quotes: dict[str, Mapping[str, Any]] = {}
    for key in ("text_quotes", "img_quotes"):
        for quote in raw.get(key) or []:
            quotes[str(quote["quote_id"])] = quote
    gold = []
    for quote_id in raw.get("gold_quotes") or []:
        quote = quotes.get(str(quote_id))
        if quote is None:
            raise MMDocFormatError(f"line {line}: gold quote {quote_id!r} is not among the quotes")
        page = quote.get("page_id")
        if not isinstance(page, int) or isinstance(page, bool):
            raise MMDocFormatError(f"line {line}: gold quote {quote_id!r} has no page")
        gold.append(
            GoldQuote(
                quote_id=str(quote_id),
                kind=str(quote.get("type") or ""),
                text=str(quote.get("text") or ""),
                page_id=page,
            )
        )
    if not gold:
        raise MMDocFormatError(f"line {line}: question {q_id} has no gold quotes")
    return Record(
        q_id=q_id,
        doc_name=doc_name,
        question=question,
        question_type=str(raw.get("question_type") or ""),
        gold=tuple(gold),
        answer_short=str(raw.get("answer_short") or ""),
    )


def parse_records(lines: Iterable[str]) -> list[Record]:
    records = []
    for number, text in enumerate(lines, start=1):
        if not text.strip():
            continue
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as exc:
            raise MMDocFormatError(f"line {number}: not JSON ({exc.msg})") from exc
        records.append(parse_record(raw, number))
    return records


def load_records(path: Path) -> list[Record]:
    # Split on "\n" only: str.splitlines also breaks on U+2028 and form feeds, which occur raw
    # inside JSON strings of this file (a real row broke the loader on line 1677).
    return parse_records(path.read_text(encoding="utf-8").split("\n"))


# ----- mapping to retrieval questions ---------------------------------------------------------


def gold_pages(record: Record) -> list[int]:
    """The distinct 1-based pages of the gold quotes, in order."""
    return sorted({pdf_page(quote.page_id) for quote in record.gold})


def retrieval_type(record: Record) -> str:
    """table when a gold quote is a table; multi_section when the gold spans two or more pages;
    otherwise factual (one text or figure page). MMDocRAG has no cross-document questions."""
    if any(quote.kind == "table" for quote in record.gold):
        return "table"
    if len(gold_pages(record)) > 1:
        return "multi_section"
    return "factual"


def question_entry(record: Record) -> dict[str, Any]:
    """One item of ``questions.yaml``. Gold: one page span per distinct gold page. Evidence: the
    benchmark's text of the text-type gold quotes (not checked against the PDF). ``verified`` stays
    false because nobody on this project checked the item. ``reference`` is the benchmark's short
    answer (``answer_short``), the gold answer that generation scoring compares against (phase B);
    it is not used for retrieval gold."""
    document = f"{record.doc_name}.pdf"
    evidence = [
        {"document": document, "quote": quote.text}
        for quote in record.gold
        if quote.kind == "text" and quote.text.strip()
    ]
    return {
        "id": f"mmdoc-{record.q_id:04d}",
        "question": record.question,
        "type": retrieval_type(record),
        "gold": [
            {"document": document, "page_start": page, "page_end": page}
            for page in gold_pages(record)
        ],
        "evidence": evidence,
        "drafted_by": DRAFTED_BY,
        "verified": False,
        "reference": record.answer_short.strip() or None,
    }


def write_questions(entries: list[dict[str, Any]], path: Path) -> Path:
    """Write the questions file and validate it with the retrieval question loader."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# MMDocRAG sample (issue #260). Generated by `simxai-langfuse-eval mmdocrag sample`.\n"
        "# Gold is the benchmark's gold quotes mapped to pages; not verified by this project.\n"
    )
    body = yaml.safe_dump({"questions": entries}, allow_unicode=True, sort_keys=False, width=120)
    path.write_text(header + body, encoding="utf-8")
    load_questions(path)
    return path


# ----- sampling and cost -----------------------------------------------------------------------


def vlm_seconds(pages: int) -> float:
    """Estimated VLM parse time, from the corpus ingest rate (seconds per page)."""
    return pages * SECONDS_PER_PAGE


def select_sample(
    records: Iterable[Record],
    page_count: Callable[[str], int],
    *,
    seed: int = SAMPLE_SEED,
    max_questions: int = MAX_QUESTIONS,
    budget_seconds: float = BUDGET_SECONDS,
    seconds_per_page: float = SECONDS_PER_PAGE,
) -> Sample:
    """Seeded, greedy, budgeted sample.

    The questions are put in a seeded random order. Each is taken when its document is already in
    the sample (free) or when the document's pages still fit the page budget; a document that does
    not fit is skipped, so a smaller one later in the order can still be taken. The sample stops at
    ``max_questions``. The result never exceeds the budget.
    """
    max_pages = math.floor(budget_seconds / seconds_per_page + 1e-9)
    ordered = sorted(records, key=lambda record: record.q_id)
    # A seeded shuffle for reproducible selection, not for security.
    order = random.Random(seed).sample(ordered, len(ordered))  # noqa: S311
    pages_of: dict[str, int] = {}
    rejected: set[str] = set()
    chosen: list[Record] = []
    for record in order:
        if len(chosen) >= max_questions:
            break
        document = record.doc_name
        if document in rejected:
            continue
        if document not in pages_of:
            count = page_count(document)
            if sum(pages_of.values()) + count > max_pages:
                rejected.add(document)
                continue
            pages_of[document] = count
        chosen.append(record)
    pages = sum(pages_of.values())
    return Sample(
        records=tuple(sorted(chosen, key=lambda record: record.q_id)),
        page_counts=dict(sorted(pages_of.items())),
        seconds=pages * seconds_per_page,
    )


# ----- files ----------------------------------------------------------------------------------


def sha256_matches(path: Path, sha256: str, size: int) -> bool:
    return path.stat().st_size == size and sha256_of(path) == sha256


def _tls_verify() -> Any:
    """The OS trust store when ``truststore`` is installed (a corporate CA breaks certifi's
    bundle on the project's Windows machines); otherwise httpx's default bundle."""
    try:
        import truststore
    except ImportError:
        return True
    return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)


def stream_url(url: str, target: Path) -> None:
    """Stream one file to ``target`` (the archive is about 1 GB, so it is never held in memory)."""
    with (
        httpx.Client(
            verify=_tls_verify(),
            headers={"User-Agent": _USER_AGENT},
            follow_redirects=True,
            timeout=600,
        ) as client,
        client.stream("GET", url) as response,
    ):
        response.raise_for_status()
        with target.open("wb") as handle:
            for chunk in response.iter_bytes(1 << 20):
                handle.write(chunk)


def fetch_file(
    name: str,
    dest_dir: Path,
    *,
    pins: Mapping[str, tuple[str, int]] = PINS,
    stream: Callable[[str, Path], None] = stream_url,
) -> Path:
    """Download one pinned file unless it is already present and matches its pin."""
    sha256, size = pins[name]
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / name
    if target.exists() and sha256_matches(target, sha256, size):
        return target
    partial = dest_dir / (name + ".part")
    stream(BASE_URL + name, partial)
    if not sha256_matches(partial, sha256, size):
        partial.unlink(missing_ok=True)
        raise MMDocFormatError(f"{name}: size or sha256 does not match the pinned value")
    partial.replace(target)
    return target


def pdf_page_count(data: bytes) -> int:
    """Pages of a PDF held in memory (pdfplumber, the backend's parser library)."""
    import pdfplumber

    with pdfplumber.open(io.BytesIO(data)) as pdf:
        return len(pdf.pages)


def _member_for(archive: zipfile.ZipFile, name: str) -> zipfile.ZipInfo:
    matches = [
        info
        for info in archive.infolist()
        if not info.is_dir() and PurePosixPath(info.filename).name == name
    ]
    if not matches:
        raise MMDocFormatError(f"{name} is not in {PDF_ARCHIVE}")
    member = matches[0]
    parts = PurePosixPath(member.filename).parts
    if member.filename.startswith("/") or ".." in parts:
        raise MMDocFormatError(f"unsafe member name in {PDF_ARCHIVE}: {member.filename}")
    return member


def page_counter(archive_path: Path) -> Callable[[str], int]:
    """Page count of a document's PDF inside the archive, read once per document."""
    cache: dict[str, int] = {}

    def count(document: str) -> int:
        if document not in cache:
            with zipfile.ZipFile(archive_path) as archive:
                member = _member_for(archive, f"{document}.pdf")
                cache[document] = pdf_page_count(archive.read(member))
        return cache[document]

    return count


def extract_pdfs(archive_path: Path, names: Iterable[str], out_dir: Path) -> list[Path]:
    """Copy the named PDFs out of the archive. Other members are never written."""
    wanted = list(names)
    written: list[Path] = []
    with zipfile.ZipFile(archive_path) as archive:
        members = {name: _member_for(archive, name) for name in wanted}
        out_dir.mkdir(parents=True, exist_ok=True)
        for name in wanted:
            data = archive.read(members[name])
            if not data.startswith(_PDF_MAGIC):
                raise MMDocFormatError(f"{name}: the archive member is not a PDF")
            target = out_dir / name
            target.write_bytes(data)
            written.append(target)
    return written
