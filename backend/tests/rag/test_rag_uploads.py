"""Upload validation at the validation layer: type by extension AND content, size, filename."""

import asyncio
import io

import pytest

from src.rag.uploads import UploadRejected, read_bounded, sanitize_name, validate_upload

MB = 1024 * 1024
PDF_BYTES = b"%PDF-1.4\n% fake body for validation only\n"


@pytest.mark.parametrize(
    ("name", "content", "kind"),
    [
        ("notes.md", b"# Title\n\nSome text.\n", "md"),
        ("NOTES.MD", b"# Title\n", "md"),
        ("readme.txt", "plain text, unicode ok: é".encode(), "txt"),
        ("paper.pdf", PDF_BYTES, "pdf"),
    ],
)
def test_accepted_types_pass_validation(name, content, kind):
    upload = validate_upload(name, content, max_bytes=MB)

    assert upload.kind == kind
    assert upload.content == content


@pytest.mark.parametrize("name", ["malware.exe", "data.csv", "model.pkl", "noext"])
def test_other_extensions_are_415(name):
    with pytest.raises(UploadRejected) as info:
        validate_upload(name, b"hello", max_bytes=MB)

    assert info.value.status_code == 415


def test_pdf_name_with_text_content_is_415():
    with pytest.raises(UploadRejected) as info:
        validate_upload("fake.pdf", b"just some text", max_bytes=MB)

    assert info.value.status_code == 415


def test_markdown_name_with_binary_content_is_415():
    with pytest.raises(UploadRejected) as info:
        validate_upload("notes.md", b"# head\x00\x01\x02", max_bytes=MB)

    assert info.value.status_code == 415


def test_markdown_that_is_not_utf8_is_415():
    with pytest.raises(UploadRejected) as info:
        validate_upload("notes.txt", b"caf\xe9 without utf-8", max_bytes=MB)

    assert info.value.status_code == 415


def test_empty_file_is_422():
    with pytest.raises(UploadRejected) as info:
        validate_upload("empty.md", b"", max_bytes=MB)

    assert info.value.status_code == 422


def test_file_over_the_limit_is_413():
    with pytest.raises(UploadRejected) as info:
        validate_upload("big.md", b"x" * (MB + 1), max_bytes=MB)

    assert info.value.status_code == 413


def test_read_bounded_stops_at_the_limit_with_413():
    class Source:
        def __init__(self, data: bytes) -> None:
            self._buffer = io.BytesIO(data)

        async def read(self, size: int = -1) -> bytes:
            return self._buffer.read(size)

    assert asyncio.run(read_bounded(Source(b"a" * 10), max_bytes=10)) == b"a" * 10
    with pytest.raises(UploadRejected) as info:
        asyncio.run(read_bounded(Source(b"a" * 11), max_bytes=10))
    assert info.value.status_code == 413


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("../../etc/passwd.md", "passwd.md"),
        ("..\\..\\windows\\evil.txt", "evil.txt"),
        ("my paper; rm -rf (v2).md", "my paper_ rm -rf _v2.md"),
        ("ünïcode name.TXT", "n_code name.txt"),
        (".hidden.md", "hidden.md"),
    ],
)
def test_filenames_are_sanitised(raw, expected):
    assert sanitize_name(raw) == expected


def test_a_filename_with_nothing_usable_is_422():
    with pytest.raises(UploadRejected) as info:
        sanitize_name("...md")

    assert info.value.status_code == 422


def test_very_long_stems_are_capped():
    name = sanitize_name("a" * 500 + ".md")

    assert name.endswith(".md")
    assert len(name) <= 120 + 3
