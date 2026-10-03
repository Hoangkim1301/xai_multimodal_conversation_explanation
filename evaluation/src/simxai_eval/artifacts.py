from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Iterable, Mapping
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel

REDACTED = "[REDACTED]"
SECRET_KEY_SUFFIXES = ("authorization", "api_key", "apikey", "token", "secret", "password")


def _is_secret_key(key: Any) -> bool:
    normalized = str(key).casefold()
    return normalized.endswith(SECRET_KEY_SUFFIXES)


def redact_secrets(value: Any) -> Any:
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    if isinstance(value, Mapping):
        redacted: dict[Any, Any] = {}
        for key, item in value.items():
            normalized_key = str(key).casefold()
            if _is_secret_key(normalized_key):
                redacted[key] = REDACTED
            else:
                redacted[key] = redact_secrets(item)
        return redacted
    if isinstance(value, list):
        return [redact_secrets(item) for item in value]
    if isinstance(value, tuple):
        return [redact_secrets(item) for item in value]
    return value


def to_jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, set):
        return sorted(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class ArtifactWriter:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    @classmethod
    def create(cls, root: Path, manifest: Any | None = None) -> ArtifactWriter:
        """Create a writer without emitting the retired run-manifest artifact."""
        return cls(root)

    def write_json(self, name: str, payload: Any) -> Path:
        target = self._resolve_new_target(name)
        serialized = (
            json.dumps(
                redact_secrets(payload),
                indent=2,
                sort_keys=True,
                default=to_jsonable,
            )
            + "\n"
        )
        return self._publish(target, serialized.encode("utf-8"))

    def replace_json(self, name: str, payload: Any) -> Path:
        """Atomically replace an existing JSON artifact while retaining redaction."""
        target = self._resolve_existing_target(name)
        serialized = (
            json.dumps(
                redact_secrets(payload),
                indent=2,
                sort_keys=True,
                default=to_jsonable,
            )
            + "\n"
        )
        return self._publish_replace(target, serialized.encode("utf-8"))

    def write_text(self, name: str, content: str) -> Path:
        target = self._resolve_new_target(name)
        return self._publish(target, content.encode("utf-8"))

    def write_jsonl(self, name: str, payloads: Iterable[Any]) -> Path:
        target = self._resolve_new_target(name)
        lines = [
            json.dumps(
                redact_secrets(payload),
                sort_keys=True,
                default=to_jsonable,
            )
            for payload in payloads
        ]
        serialized = "\n".join(lines) + ("\n" if lines else "")
        return self._publish(target, serialized.encode("utf-8"))

    def _resolve_new_target(self, name: str) -> Path:
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Artifact name must be a safe relative path")
        target = (self.root / relative).resolve()
        if target == self.root or self.root not in target.parents:
            raise ValueError("Artifact name must be a safe relative path")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise FileExistsError(target)
        return target

    def _resolve_existing_target(self, name: str) -> Path:
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Artifact name must be a safe relative path")
        target = (self.root / relative).resolve()
        if target == self.root or self.root not in target.parents:
            raise ValueError("Artifact name must be a safe relative path")
        if not target.exists():
            raise FileNotFoundError(target)
        return target

    @staticmethod
    def _publish(target: Path, content: bytes) -> Path:
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=target.parent,
                prefix=f"{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
                temporary.write(content)
                temporary.flush()
                os.fsync(temporary.fileno())
            try:
                os.link(temporary_path, target)
            except FileExistsError as exc:
                raise FileExistsError(target) from exc
            return target
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    @staticmethod
    def _publish_replace(target: Path, content: bytes) -> Path:
        with tempfile.NamedTemporaryFile(
            dir=target.parent, prefix=f"{target.name}.", suffix=".tmp", delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(content)
            temporary.flush()
            os.fsync(temporary.fileno())
        try:
            os.replace(temporary_path, target)
            return target
        finally:
            temporary_path.unlink(missing_ok=True)
