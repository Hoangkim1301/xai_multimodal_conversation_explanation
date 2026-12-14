"""Upload validation for the RAG routes: type, content sniff, size and filename.

Pure Python (no FastAPI import). The routes turn ``UploadRejected`` into an HTTP response.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Protocol

UPLOAD_SUFFIXES = (".pdf", ".md", ".txt")
_READ_CHUNK = 1024 * 1024
_MAX_STEM = 120
_UNSAFE = re.compile(r"[^A-Za-z0-9._ -]")


class UploadRejected(Exception):
    """An upload that must not be stored. ``status_code`` is the HTTP status to answer with."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class _Readable(Protocol):
    async def read(self, size: int = -1) -> bytes: ...


@dataclass(frozen=True)
class ValidatedUpload:
    name: str
    kind: str  # "pdf" | "md" | "txt"
    content: bytes


def sanitize_name(raw: str) -> str:
    """Keep the last path component, replace anything outside ``[A-Za-z0-9._ -]``, cap length.

    Raises ``UploadRejected`` (422) when nothing usable is left.
    """
    base = PurePosixPath(raw.replace("\\", "/")).name
    stem, dot, suffix = base.rpartition(".")
    if not dot:
        stem, suffix = base, ""
    stem = _UNSAFE.sub("_", stem).strip(" ._")[:_MAX_STEM]
    if not stem:
        raise UploadRejected(422, "The filename has no usable characters.")
    return f"{stem}.{suffix.lower()}" if suffix else stem


def check_content(name: str, content: bytes, max_bytes: int) -> str:
    """Return the kind for ``name`` when ``content`` matches its extension, else raise.

    Extension decides the candidate type; the bytes must agree (``%PDF-`` header for PDF,
    UTF-8 text without NUL bytes for md and txt). Size and emptiness are checked here too.
    """
    suffix = PurePosixPath(name).suffix.lower()
    if suffix not in UPLOAD_SUFFIXES:
        raise UploadRejected(415, "Only .pdf, .md and .txt files are accepted.")
    if len(content) > max_bytes:
        raise UploadRejected(413, _too_large(max_bytes))
    if not content:
        raise UploadRejected(422, "The file is empty.")
    kind = suffix.lstrip(".")
    if kind == "pdf":
        if not content.startswith(b"%PDF-"):
            raise UploadRejected(415, "The file has a .pdf name but is not a PDF.")
        return kind
    if b"\x00" in content:
        raise UploadRejected(415, "The file looks binary; .md and .txt must be plain text.")
    try:
        content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise UploadRejected(415, "The file is not UTF-8 text.") from exc
    return kind


def validate_upload(raw_name: str, content: bytes, max_bytes: int) -> ValidatedUpload:
    """Sanitise the name, then check the bytes against it. Raises ``UploadRejected``."""
    name = sanitize_name(raw_name)
    kind = check_content(name, content, max_bytes)
    return ValidatedUpload(name=name, kind=kind, content=content)


async def read_bounded(file: _Readable, max_bytes: int) -> bytes:
    """Read an upload in chunks; stop as soon as it exceeds ``max_bytes`` (413)."""
    buffer = bytearray()
    while True:
        chunk = await file.read(_READ_CHUNK)
        if not chunk:
            return bytes(buffer)
        buffer.extend(chunk)
        if len(buffer) > max_bytes:
            raise UploadRejected(413, _too_large(max_bytes))


def _too_large(max_bytes: int) -> str:
    return f"The file exceeds the upload limit of {max_bytes} bytes (RAG_MAX_UPLOAD_MB)."
