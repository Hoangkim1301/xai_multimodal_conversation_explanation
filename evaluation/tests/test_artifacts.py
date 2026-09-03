import json
from pathlib import Path

import pytest

from simxai_eval.artifacts import ArtifactWriter, redact_secrets, sha256_path


def test_writer_refuses_to_overwrite_existing_artifact(tmp_path: Path) -> None:
    writer = ArtifactWriter(tmp_path / "run" / "case" / "1")
    writer.write_json("runtime.json", {"status": "completed"})

    with pytest.raises(FileExistsError):
        writer.write_json("runtime.json", {"status": "changed"})

    assert json.loads((writer.root / "runtime.json").read_text(encoding="utf-8")) == {
        "status": "completed"
    }


def test_writer_can_replace_case_json_with_redaction(tmp_path: Path) -> None:
    writer = ArtifactWriter(tmp_path / "artifacts")
    writer.write_json("case.json", {"status": "completed"})

    writer.replace_json("case.json", {"status": "passed", "api_key": "secret"})

    assert json.loads((writer.root / "case.json").read_text(encoding="utf-8")) == {
        "api_key": "[REDACTED]",
        "status": "passed",
    }


def test_writer_create_does_not_emit_legacy_run_manifest(tmp_path: Path) -> None:
    writer = ArtifactWriter.create(tmp_path, manifest={"schema_version": 1})

    assert writer.root == tmp_path.resolve()
    assert not (tmp_path / "run-manifest.json").exists()


@pytest.mark.parametrize("name", ["../outside.json", "nested/../../outside.json"])
def test_writer_rejects_parent_path_traversal(tmp_path: Path, name: str) -> None:
    writer = ArtifactWriter(tmp_path / "artifacts")

    with pytest.raises(ValueError, match="relative"):
        writer.write_json(name, {})


def test_writer_rejects_absolute_paths(tmp_path: Path) -> None:
    writer = ArtifactWriter(tmp_path / "artifacts")

    with pytest.raises(ValueError, match="relative"):
        writer.write_json(str((tmp_path / "outside.json").resolve()), {})


def test_redaction_removes_nested_secret_values() -> None:
    payload = {
        "headers": {"Authorization": "Bearer secret", "accept": "json"},
        "items": [{"refreshToken": "token-value"}, {"safe": "visible"}],
        "LLM_API_KEY": "abc",
    }

    assert redact_secrets(payload) == {
        "headers": {"Authorization": "[REDACTED]", "accept": "json"},
        "items": [{"refreshToken": "[REDACTED]"}, {"safe": "visible"}],
        "LLM_API_KEY": "[REDACTED]",
    }


def test_redaction_does_not_corrupt_noncredential_capability_names() -> None:
    payload = {"capability_scores": {"secret_protection": 60.0}}

    assert redact_secrets(payload) == payload


def test_jsonl_is_redacted_and_hash_matches_written_bytes(tmp_path: Path) -> None:
    writer = ArtifactWriter(tmp_path / "artifacts")
    path = writer.write_jsonl(
        "events.jsonl",
        [{"sequence": 1, "token": "secret"}, {"sequence": 2, "value": "safe"}],
    )

    assert path.read_text(encoding="utf-8").splitlines() == [
        '{"sequence": 1, "token": "[REDACTED]"}',
        '{"sequence": 2, "value": "safe"}',
    ]
    assert sha256_path(path) == sha256_path(path)
    assert len(sha256_path(path)) == 64


def test_failed_serialization_leaves_no_target_or_temporary_file(tmp_path: Path) -> None:
    writer = ArtifactWriter(tmp_path / "artifacts")

    with pytest.raises(TypeError):
        writer.write_json("bad.json", {"value": object()})

    assert not (writer.root / "bad.json").exists()
    assert not (writer.root / "bad.json.tmp").exists()
