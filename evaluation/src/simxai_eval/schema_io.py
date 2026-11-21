from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ValidationError

from simxai_eval.contracts import (
    CaseArtifact,
    RunIndex,
    RunSummary,
    Scenario,
    SemanticEvaluation,
    SuiteManifest,
    TraceEvent,
)

SCHEMA_MODELS: dict[str, type[BaseModel]] = {
    "case-artifact.schema.json": CaseArtifact,
    "scenario.schema.json": Scenario,
    "run-index.schema.json": RunIndex,
    "semantic-evaluation.schema.json": SemanticEvaluation,
    "summary.schema.json": RunSummary,
    "trace-event.schema.json": TraceEvent,
}


def _load_yaml_mapping(path: Path, kind: str) -> dict[str, Any]:
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Invalid {kind} {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid {kind} {path}: expected a YAML mapping")
    return payload


def load_scenario(path: Path) -> Scenario:
    try:
        return Scenario.model_validate(_load_yaml_mapping(path, "scenario"))
    except (ValidationError, ValueError) as exc:
        raise ValueError(f"Invalid scenario {path}: {exc}") from exc


def find_scenario_path(cases_root: Path, scenario_id: str) -> Path:
    """Resolve a scenario file by its ``id`` field, independent of the file name."""
    matches = [
        path
        for path in sorted(cases_root.glob("*.yaml"))
        if _load_yaml_mapping(path, "scenario").get("id") == scenario_id
    ]
    if not matches:
        raise ValueError(f"No scenario with id {scenario_id!r} in {cases_root}")
    if len(matches) > 1:
        raise ValueError(f"Duplicate scenario id {scenario_id!r}: {[p.name for p in matches]}")
    return matches[0]


def load_suite(path: Path) -> SuiteManifest:
    try:
        suite = SuiteManifest.model_validate(_load_yaml_mapping(path, "suite"))
    except (ValidationError, ValueError) as exc:
        raise ValueError(f"Invalid suite {path}: {exc}") from exc
    if len(suite.scenario_ids) != len(set(suite.scenario_ids)):
        raise ValueError(f"Invalid suite {path}: duplicate scenario IDs")
    return suite


def export_schemas(output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for filename in sorted(SCHEMA_MODELS):
        path = output_dir / filename
        schema = SCHEMA_MODELS[filename].model_json_schema()
        path.write_text(
            json.dumps(schema, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        written.append(path)
    return written
