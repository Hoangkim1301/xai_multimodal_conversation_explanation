"""Shared bounded upload-copy helpers for FastAPI file endpoints."""

from pathlib import Path

from fastapi import HTTPException, UploadFile

_UPLOAD_CHUNK_SIZE = 1024 * 1024


async def copy_upload_file(
    file: UploadFile,
    destination: Path,
    max_bytes: int,
    detail: str = "File exceeds maximum allowed size",
) -> int:
    """Copy an upload in bounded chunks and remove partial output on failure."""
    if max_bytes < 0:
        raise ValueError("max_bytes must be non-negative")

    destination.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    try:
        with destination.open("wb") as output:
            while True:
                chunk = await file.read(_UPLOAD_CHUNK_SIZE)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise HTTPException(status_code=413, detail=detail)
                output.write(chunk)
    except Exception:
        destination.unlink(missing_ok=True)  # noqa: ASYNC240 — exceptional request cleanup; async storage is separate.
        raise
    return total
