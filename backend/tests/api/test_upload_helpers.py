from pathlib import Path

import pytest
from fastapi import HTTPException

from src.api.upload_helpers import copy_upload_file


class TrackingUpload:
    def __init__(self, content: bytes):
        self.content = content
        self.offset = 0
        self.requested_sizes = []

    async def read(self, size: int = -1) -> bytes:
        self.requested_sizes.append(size)
        if size == -1:
            raise AssertionError("bounded upload copying must not request the whole file")
        if self.offset >= len(self.content):
            return b""
        chunk = self.content[self.offset : self.offset + size]
        self.offset += len(chunk)
        return chunk


@pytest.mark.asyncio
async def test_copy_upload_file_reads_in_bounded_chunks_and_preserves_content(tmp_path: Path):
    upload = TrackingUpload(b"small payload")
    destination = tmp_path / "nested" / "upload.bin"

    size = await copy_upload_file(upload, destination, max_bytes=1024)

    assert size == len(upload.content)
    assert destination.read_bytes() == upload.content
    assert upload.requested_sizes
    assert all(0 < requested <= 1024 * 1024 for requested in upload.requested_sizes)


@pytest.mark.asyncio
async def test_copy_upload_file_rejects_oversize_and_removes_partial_destination(tmp_path: Path):
    upload = TrackingUpload(b"0123456789")
    destination = tmp_path / "upload.bin"

    with pytest.raises(HTTPException) as raised:
        await copy_upload_file(upload, destination, max_bytes=4)

    assert raised.value.status_code == 413
    assert not destination.exists()
