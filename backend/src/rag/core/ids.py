"""Deterministic ids, so re-ingesting the same file replaces its chunks."""

import hashlib


def document_id(*, scope: str, source: str, content: bytes) -> str:
    """Id of one document: the same scope, file name and bytes always give the same id."""
    digest = hashlib.sha256()
    for part in (scope.encode("utf-8"), source.encode("utf-8"), content):
        digest.update(len(part).to_bytes(8, "big"))
        digest.update(part)
    return digest.hexdigest()


def chunk_id(document: str, index: int) -> str:
    """Id of the ``index``-th chunk of a document."""
    return f"{document}:{index}"
