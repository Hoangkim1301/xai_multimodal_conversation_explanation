"""The retrieval corpus manifest (``rag_retrieval/corpus.yaml``) and its fetch.

PDFs are downloaded into ``rag_retrieval/corpus-pdf/`` (git-ignored) and checked against the
pinned sha256. A ``local`` entry (the project's own paper) is copied from a directory the caller
names, because that PDF is not public. ``record_hashes`` fills empty ``sha256`` lines once a first
download has been checked by hand; it edits the YAML text, so the file's layout is kept.
"""

from __future__ import annotations

import hashlib
import re
import shutil
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import httpx
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from langfuse_eval.rag_retrieval.questions import PACKAGE_ROOT

CORPUS_FILE = PACKAGE_ROOT / "rag_retrieval" / "corpus.yaml"
PDF_DIR = PACKAGE_ROOT / "rag_retrieval" / "corpus-pdf"
ARXIV_PDF_URL = "https://arxiv.org/pdf/{arxiv_id}{version}"
USER_AGENT = "simxai-langfuse-eval/0.1 (retrieval corpus fetch)"
_PDF_MAGIC = b"%PDF"
_BLOCK_START = re.compile(r"^(\s*)-\s+id:\s*(\S+)\s*$")
_EMPTY_HASH = re.compile(r"^(\s*)sha256:\s*null\s*$")


class CorpusError(RuntimeError):
    """A download, copy or hash check failed."""


class CorpusDocument(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_]*$")
    file: str = Field(pattern=r"^[A-Za-z0-9_.-]+\.pdf$")
    role: Literal["subject", "related", "general"]
    title: str = Field(min_length=3)
    authors: list[str] = Field(min_length=1)
    venue: str = Field(min_length=1)
    source: Literal["arxiv", "local"]
    arxiv_id: str | None = None
    arxiv_version: str | None = Field(default=None, pattern=r"^v\d+$")
    local_name: str | None = None
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _source_fields(self) -> CorpusDocument:
        if self.source == "arxiv" and not (self.arxiv_id and self.arxiv_version):
            raise ValueError("an arxiv entry needs arxiv_id and a pinned arxiv_version")
        if self.source == "local" and not self.local_name:
            raise ValueError("a local entry needs local_name")
        return self


class Corpus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    documents: list[CorpusDocument]

    @model_validator(mode="after")
    def _ids_and_files_are_unique(self) -> Corpus:
        for attribute in ("id", "file"):
            values = [getattr(doc, attribute) for doc in self.documents]
            if len(values) != len(set(values)):
                raise ValueError(f"duplicate document {attribute}")
        return self


@dataclass(frozen=True)
class FetchResult:
    id: str
    status: Literal["downloaded", "present", "copied"]
    sha256: str
    path: Path


def load_corpus(path: Path = CORPUS_FILE) -> Corpus:
    return Corpus.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def source_url(document: CorpusDocument) -> str:
    if document.source != "arxiv":
        raise CorpusError(f"{document.id} is a local entry and has no URL")
    return ARXIV_PDF_URL.format(arxiv_id=document.arxiv_id, version=document.arxiv_version)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def http_download(url: str) -> bytes:
    """GET one PDF. Raises on HTTP errors; the content check happens in ``fetch_document``."""
    response = httpx.get(
        url, headers={"User-Agent": USER_AGENT}, follow_redirects=True, timeout=180
    )
    response.raise_for_status()
    return response.content


def fetch_document(
    document: CorpusDocument,
    pdf_dir: Path,
    *,
    download: Callable[[str], bytes],
    local_dir: Path | None = None,
) -> FetchResult:
    pdf_dir.mkdir(parents=True, exist_ok=True)
    target = pdf_dir / document.file
    if target.exists() and document.sha256 and sha256_of(target) == document.sha256:
        return FetchResult(document.id, "present", document.sha256, target)

    if document.source == "local":
        if local_dir is None or not (local_dir / str(document.local_name)).is_file():
            raise CorpusError(
                f"{document.id}: {document.local_name} not found; copy the file into the "
                "directory given as --local-dir"
            )
        content_path = local_dir / str(document.local_name)
        status: Literal["downloaded", "present", "copied"] = "copied"
        if not content_path.read_bytes().startswith(_PDF_MAGIC):
            raise CorpusError(f"{document.id}: {document.local_name} is not a PDF")
        digest = sha256_of(content_path)
        _check_hash(document, digest)
        shutil.copyfile(content_path, target)
        return FetchResult(document.id, status, digest, target)

    content = download(source_url(document))
    if not content.startswith(_PDF_MAGIC):
        raise CorpusError(f"{document.id}: the download is not a PDF")
    digest = hashlib.sha256(content).hexdigest()
    _check_hash(document, digest)
    target.write_bytes(content)
    return FetchResult(document.id, "downloaded", digest, target)


def _check_hash(document: CorpusDocument, digest: str) -> None:
    if document.sha256 and document.sha256 != digest:
        raise CorpusError(
            f"{document.id}: sha256 {digest} does not match the pinned {document.sha256}"
        )


def fetch_corpus(
    corpus: Corpus,
    pdf_dir: Path,
    *,
    download: Callable[[str], bytes] = http_download,
    local_dir: Path | None = None,
) -> list[FetchResult]:
    """Fetch every document; a failure stops the run so a partial corpus is never used silently."""
    return [
        fetch_document(doc, pdf_dir, download=download, local_dir=local_dir)
        for doc in corpus.documents
    ]


def record_hashes(path: Path, hashes: Mapping[str, str]) -> list[str]:
    """Write ``sha256`` for the named entries that still have ``sha256: null``. Returns the ids."""
    recorded: list[str] = []
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    current: str | None = None
    for index, line in enumerate(lines):
        start = _BLOCK_START.match(line.rstrip("\r\n"))
        if start:
            current = start.group(2)
            continue
        empty = _EMPTY_HASH.match(line.rstrip("\r\n"))
        if empty and current in hashes:
            newline = "\r\n" if line.endswith("\r\n") else "\n"
            lines[index] = f"{empty.group(1)}sha256: {hashes[current]}{newline}"
            recorded.append(current)
    path.write_text("".join(lines), encoding="utf-8")
    return recorded


def pending_hashes(results: Iterable[FetchResult], corpus: Corpus) -> dict[str, str]:
    """The hashes of documents that have none pinned yet (input to ``record_hashes``)."""
    pinned = {doc.id: doc.sha256 for doc in corpus.documents}
    return {r.id: r.sha256 for r in results if not pinned.get(r.id)}
