"""Safe storage for small text documents attached to registered models."""

from __future__ import annotations

import fnmatch
import hashlib
import shutil
from pathlib import Path

from src.config.settings import settings

MAX_DOCUMENTS = 20
MAX_DOCUMENT_BYTES = 1024 * 1024
_ALLOWED_EXTENSIONS = {".md", ".txt"}
_MAX_FILENAME_LENGTH = 120
_WINDOWS_RESERVED_NAMES = {"con", "prn", "aux", "nul"} | {
    f"{prefix}{number}"
    for prefix in ("com", "lpt")
    for number in range(1, 10)
}


def list_documents(model_id: str, pattern: str = "*") -> list[str]:
    """List allowed document names for one model, optionally matching a filename glob."""
    _validate_pattern(pattern)
    directory = _model_directory(model_id)
    if not directory.is_dir():
        return []

    return sorted(
        (
            path.name
            for path in directory.iterdir()
            if path.is_file()
            and not path.is_symlink()
            and path.suffix.casefold() in _ALLOWED_EXTENSIONS
            and fnmatch.fnmatchcase(path.name.casefold(), pattern.casefold())
        ),
        key=str.casefold,
    )


def read_documents(model_id: str, pattern: str = "*") -> list[tuple[str, str]]:
    """Read approved UTF-8 documents matching a filename-only glob."""
    directory = _model_directory(model_id)
    return [
        (filename, (directory / filename).read_text(encoding="utf-8"))
        for filename in list_documents(model_id, pattern)
    ]


def save_document(model_id: str, filename: str, content: str) -> str:
    """Create a validated document without replacing an existing name."""
    _validate_filename(filename)
    content_bytes = content.encode("utf-8")
    if len(content_bytes) > MAX_DOCUMENT_BYTES:
        raise ValueError("Document exceeds the 1 MiB limit")

    directory = _model_directory(model_id)
    directory.mkdir(parents=True, exist_ok=True)
    documents = list_documents(model_id)
    if any(name.casefold() == filename.casefold() for name in documents):
        raise FileExistsError("A document with this name already exists")
    if len(documents) >= MAX_DOCUMENTS:
        raise FileExistsError("A model can have at most 20 knowledge documents")

    destination = directory / filename
    try:
        with destination.open("x", encoding="utf-8", newline="") as document_file:
            document_file.write(content)
    except FileExistsError as exc:
        raise FileExistsError("A document with this name already exists") from exc
    return filename


def delete_document(model_id: str, filename: str) -> bool:
    """Delete one allowed document by case-insensitive basename."""
    _validate_filename(filename)
    directory = _model_directory(model_id)
    for existing_name in list_documents(model_id):
        if existing_name.casefold() == filename.casefold():
            (directory / existing_name).unlink()
            return True
    return False


def delete_model_documents(model_id: str) -> None:
    """Remove a model's knowledge directory; safe to call repeatedly."""
    directory = _model_directory(model_id)
    if directory.exists():
        shutil.rmtree(directory)


def _model_directory(model_id: str) -> Path:
    safe_key = hashlib.sha256(model_id.encode("utf-8")).hexdigest()
    return Path(settings.upload_dir).resolve() / "knowledge" / safe_key


def _validate_filename(filename: str) -> None:
    if (
        not filename
        or len(filename) > _MAX_FILENAME_LENGTH
        or filename.startswith(".")
        or filename[-1] in {".", " "}
        or any(char in filename for char in ("/", "\\", ":", "\0"))
    ):
        raise ValueError("Filename must be a safe basename")

    suffix = Path(filename).suffix.casefold()
    stem = Path(filename).stem.casefold()
    if suffix not in _ALLOWED_EXTENSIONS or stem in _WINDOWS_RESERVED_NAMES:
        raise ValueError("Only .md and .txt filenames are allowed")


def _validate_pattern(pattern: str) -> None:
    if (
        not pattern
        or len(pattern) > _MAX_FILENAME_LENGTH
        or ".." in pattern
        or any(char in pattern for char in ("/", "\\", "\0"))
    ):
        raise ValueError("Pattern must match filenames only")
