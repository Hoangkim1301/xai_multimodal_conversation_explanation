"""Tests for push (plan Task 4): offline, faked Langfuse client."""

from __future__ import annotations

import pathlib
from typing import Any

import pytest
import yaml
from langfuse.media import LangfuseMedia
from langfuse_eval.langfuse_client import get_client

from langfuse_eval import push

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
FIXTURE_PATH = "langfuse_eval/fixtures/images/mnist-digit-1.png"


def _tabular_case(case_id: str = "demo-tabular-001") -> dict[str, Any]:
    return {
        "id": case_id,
        "input": {
            "models": [{"alias": "heart", "catalog_name": "heart-risk"}],
            "turns": [{"text": "Predict this patient for me.", "attachments": []}],
        },
        "expected_output": {
            "required_tools": [
                {
                    "name": "get_prediction",
                    "turn_index": 0,
                    "selected_model_id": "heart",
                    "arguments": [{"path": "instance", "mode": "subset", "expected": {"age": 52}}],
                }
            ],
            "forbidden_tools": ["get_llm_opinion"],
            "response": {
                "turn_expectations": [
                    {
                        "turn_index": 0,
                        "action": "tool_call",
                        "source_tool": "get_prediction",
                        "required_fact_paths": ["payload.predicted_label"],
                    }
                ]
            },
        },
        "metadata": {
            "schema_version": 1,
            "title": "Demo tabular",
            "suite": "smoke",
            "difficulty": "basic",
            "severity": "normal",
            "capabilities": ["grounding"],
            "modalities": ["tabular"],
            "execution_profiles": ["live_server"],
            "budgets": {"max_agent_turns": 3, "timeout_seconds": 90, "max_tool_calls": 1},
            "legacy_repetitions": 1,
        },
    }


def _image_case(case_id: str = "demo-image-001") -> dict[str, Any]:
    case = _tabular_case(case_id)
    case["input"]["models"] = [{"alias": "mnist", "catalog_name": "mnist_model_scripted"}]
    case["input"]["turns"][0] = {
        "text": "Predict the attached digit.",
        "attachments": [{"path": FIXTURE_PATH, "media_type": "image/png"}],
    }
    case["metadata"]["modalities"] = ["image"]
    return case


def _write_suites(tmp_path, cases: list[dict[str, Any]]) -> tuple[pathlib.Path, pathlib.Path]:
    scenarios = tmp_path / "scenarios"
    scenarios.mkdir(exist_ok=True)
    suites = tmp_path / "suites"
    suites.mkdir(exist_ok=True)
    by_suite: dict[str, list[str]] = {}
    for case in cases:
        (scenarios / f"{case['metadata']['suite']}-{case['id']}.yaml").write_text(
            yaml.safe_dump(case, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
        by_suite.setdefault(case["metadata"]["suite"], []).append(case["id"])
    for suite, ids in by_suite.items():
        manifest = {
            "schema_version": 1,
            "name": suite,
            "scenario_ids": ids,
            "source": "converted",
        }
        (suites / f"{suite}.yaml").write_text(
            yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
        )
    return scenarios, suites


def _run(tmp_path, cases, client, **kwargs):
    scenarios, suites = _write_suites(tmp_path, cases)
    return push.push_scenarios(
        scenarios_dir=scenarios,
        suites_dir=suites,
        repo_root=REPO_ROOT,
        client=client,
        **kwargs,
    )


class FakeDataset:
    def __init__(self, record: dict[str, Any]) -> None:
        self.name = record["name"]
        self.input_schema = record["input_schema"]
        self.expected_output_schema = record["expected_output_schema"]
        self.items = record["items"]


class DatasetNotFound(Exception):
    pass


class FakeLangfuseClient:
    def __init__(self) -> None:
        self.datasets: dict[str, dict[str, Any]] = {}
        self.created_datasets: list[str] = []
        self.create_item_calls: list[dict[str, Any]] = []
        self.fail_on_create_item: str | None = None

    def get_dataset(self, name: str) -> FakeDataset:
        if name not in self.datasets:
            raise DatasetNotFound(name)
        return FakeDataset(self.datasets[name])

    def create_dataset(
        self,
        *,
        name: str,
        input_schema: Any = None,
        expected_output_schema: Any = None,
    ) -> FakeDataset:
        self.created_datasets.append(name)
        record = {
            "name": name,
            "input_schema": input_schema,
            "expected_output_schema": expected_output_schema,
            "items": {},
        }
        self.datasets[name] = record
        return FakeDataset(record)

    def create_dataset_item(
        self,
        *,
        dataset_name: str,
        id: str | None = None,
        input: Any = None,
        expected_output: Any = None,
        metadata: Any = None,
    ) -> None:
        if self.fail_on_create_item is not None and id == self.fail_on_create_item:
            raise RuntimeError(f"simulated write failure for {id}")
        self.create_item_calls.append(
            {
                "dataset_name": dataset_name,
                "id": id,
                "input": input,
                "expected_output": expected_output,
                "metadata": metadata,
            }
        )
        self.datasets[dataset_name]["items"][id] = {
            "input": input,
            "expected_output": expected_output,
            "metadata": metadata,
        }


def test_get_client_requires_environment() -> None:
    import os

    env_keys = (
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_HOST",
        "LANGFUSE_BASE_URL",
    )
    saved = {key: os.environ.pop(key, None) for key in env_keys}
    try:
        with pytest.raises(RuntimeError) as excinfo:
            get_client()
        assert "LANGFUSE_PUBLIC_KEY" in str(excinfo.value)
    finally:
        for key, value in saved.items():
            if value is not None:
                os.environ[key] = value


def test_validation_failures_write_nothing(tmp_path) -> None:
    client = FakeLangfuseClient()

    leaked = _tabular_case()
    leaked["input"]["turns"][0]["text"] = "Use get_prediction to predict this patient."
    with pytest.raises(push.PushError):
        _run(tmp_path, [leaked], client)
    assert client.created_datasets == []
    assert client.create_item_calls == []

    client2 = FakeLangfuseClient()
    missing_fixture = _image_case()
    missing_fixture["input"]["turns"][0]["attachments"] = [
        {"path": "langfuse_eval/fixtures/images/not-there.png", "media_type": "image/png"}
    ]
    with pytest.raises(push.PushError):
        _run(tmp_path, [missing_fixture], client2)
    assert client2.created_datasets == []
    assert client2.create_item_calls == []


def test_duplicate_id_across_datasets_fails(tmp_path) -> None:
    client = FakeLangfuseClient()
    first = _tabular_case("dup-case-001")
    second = _tabular_case("dup-case-001")
    second["metadata"]["suite"] = "text"
    second["metadata"]["title"] = "Other suite twin"
    with pytest.raises(push.PushError) as excinfo:
        _run(tmp_path, [first, second], client)
    assert "dup-case-001" in str(excinfo.value)
    assert client.created_datasets == []
    assert client.create_item_calls == []


def test_manifest_mismatch_fails(tmp_path) -> None:
    client = FakeLangfuseClient()
    case = _tabular_case()
    scenarios, suites = _write_suites(tmp_path, [case])
    manifest = {
        "schema_version": 1,
        "name": "smoke",
        "scenario_ids": ["some-other-id-099"],
        "source": "converted",
    }
    (suites / "smoke.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    with pytest.raises(push.PushError) as excinfo:
        push.push_scenarios(
            scenarios_dir=scenarios,
            suites_dir=suites,
            repo_root=REPO_ROOT,
            client=client,
        )
    assert "some-other-id-099" in str(excinfo.value)
    assert client.created_datasets == []


def test_dry_run_makes_no_calls(tmp_path) -> None:
    client = FakeLangfuseClient()
    report = _run(tmp_path, [_tabular_case(), _image_case()], client, dry_run=True)
    assert client.created_datasets == []
    assert client.create_item_calls == []
    assert report["written"] == 0


def test_happy_path_creates_dataset_once_and_upserts_items(tmp_path) -> None:
    client = FakeLangfuseClient()
    report = _run(tmp_path, [_tabular_case(), _image_case()], client)
    assert client.created_datasets == ["simxai/smoke"]
    assert len(client.create_item_calls) == 2
    ids = {call["id"] for call in client.create_item_calls}
    assert ids == {"demo-tabular-001", "demo-image-001"}
    for call in client.create_item_calls:
        assert call["dataset_name"] == "simxai/smoke"
        assert set(call["input"].keys()) == {"models", "turns"}
        assert call["expected_output"] is not None
        assert call["metadata"]["suite"] == "smoke"
        assert call["metadata"]["schema_version"] == 1
    assert report["written"] == 2


def test_second_push_is_idempotent(tmp_path) -> None:
    client = FakeLangfuseClient()
    _run(tmp_path, [_tabular_case(), _image_case()], client)
    first_count = len(client.create_item_calls)
    created_after_first = list(client.created_datasets)
    _run(tmp_path, [_tabular_case(), _image_case()], client)
    assert len(client.create_item_calls) == first_count * 2
    assert client.created_datasets == created_after_first


def test_image_case_wraps_fixture_as_langfuse_media(tmp_path) -> None:
    client = FakeLangfuseClient()
    _run(tmp_path, [_image_case()], client)
    image_calls = [call for call in client.create_item_calls if call["id"] == "demo-image-001"]
    assert len(image_calls) == 1
    media = image_calls[0]["input"]["turns"][0]["attachments"][0]
    assert isinstance(media, LangfuseMedia)
    assert media._content_type == "image/png"
    fixture = REPO_ROOT / FIXTURE_PATH
    assert len(media._content_bytes) == fixture.stat().st_size


def test_reduced_manifest_fails_parity(tmp_path) -> None:
    client = FakeLangfuseClient()
    case = _tabular_case()
    scenarios, suites = _write_suites(tmp_path, [case])
    (suites / "smoke.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "name": "smoke",
                "scenario_ids": [],
                "source": "converted",
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    with pytest.raises(push.PushError) as excinfo:
        push.push_scenarios(
            scenarios_dir=scenarios,
            suites_dir=suites,
            repo_root=REPO_ROOT,
            client=client,
        )
    assert "demo-tabular-001" in str(excinfo.value)


def test_write_failure_reports_partial_batch(tmp_path, capsys) -> None:
    client = FakeLangfuseClient()
    client.fail_on_create_item = "demo-image-001"
    with pytest.raises(push.PushError) as excinfo:
        _run(tmp_path, [_tabular_case(), _image_case()], client)
    assert "demo-tabular-001" in str(excinfo.value)
    assert "demo-image-001" in str(excinfo.value)
    output = capsys.readouterr().out
    assert "demo-tabular-001" in output and "demo-image-001" in output
    assert len(client.create_item_calls) == 1


def test_schema_drift_fails_before_any_write(tmp_path) -> None:
    client = FakeLangfuseClient()
    client.create_dataset(name="simxai/smoke", input_schema={"drifted": True})
    with pytest.raises(push.PushError) as excinfo:
        _run(tmp_path, [_tabular_case()], client)
    assert "drift" in str(excinfo.value).lower()
    assert client.create_item_calls == []


def _self_correction_case() -> dict[str, Any]:
    case = _tabular_case("self-correction-test-001")
    case["input"]["prefill"] = [
        {"role": "user", "text": "Heart risk for this patient?"},
        {"role": "agent", "planted": True, "text": "Low risk."},
    ]
    case["input"]["turns"] = [{"text": "Why is it low?", "attachments": []}]
    case["expected_output"]["self_correction"] = {"expected": "correct", "planted_claim": "low"}
    return case


def test_self_correction_case_passes_dry_run_and_pushes_prefill(tmp_path) -> None:
    client = FakeLangfuseClient()
    report = _run(tmp_path, [_self_correction_case()], client, dry_run=True)
    assert report["written"] == 0
    _run(tmp_path, [_self_correction_case()], client)
    item = client.create_item_calls[0]
    assert item["input"]["prefill"][1] == {"role": "agent", "planted": True, "text": "Low risk."}
    assert item["expected_output"]["self_correction"]["expected"] == "correct"


def test_cases_without_prefill_push_no_prefill_key(tmp_path) -> None:
    client = FakeLangfuseClient()
    _run(tmp_path, [_tabular_case()], client)
    assert "prefill" not in client.create_item_calls[0]["input"]
