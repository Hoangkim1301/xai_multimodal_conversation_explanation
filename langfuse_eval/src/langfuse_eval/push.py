"""Validate scenarios and upsert them as Langfuse dataset items.

Rules enforced before any write (plan Task 4):

1. Every case parses against the new schema (``DatasetCase``).
2. Case ids are unique across all pushed datasets.
3. The prompt-leak rule: no turn text contains any tool name from that case's
   oracle (case-insensitive word match).
4. Every attachment path exists under ``langfuse_eval/fixtures/``.
5. Per-suite manifest parity: the set of case ids per suite equals the
   manifest's ``scenario_ids``.

Writes are idempotent: one dataset per suite (``simxai/<suite>``) with the
dataset schemas attached, one complete item per case id, upserted on every
run. When a dataset already exists, its stored schemas are compared with the
schema files and a mismatch fails loudly instead of silently updating.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Protocol

import yaml

from langfuse_eval.scenario import AttachmentRef, DatasetCase
from langfuse_eval.schemas import expected_output_schema, input_schema

DATASET_PREFIX = "simxai/"

_MEDIA_TYPES_BY_SUFFIX = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}

_FIXTURES_PREFIX = "langfuse_eval/fixtures/"


class PushError(Exception):
    """Raised when validation or a write fails."""


class _LangfuseClient(Protocol):
    """The minimal Langfuse surface push uses."""

    def get_dataset(self, name: str) -> Any: ...

    def create_dataset(
        self,
        name: str,
        input_schema: Any = None,
        expected_output_schema: Any = None,
    ) -> Any: ...

    def create_dataset_item(
        self,
        dataset_name: str,
        id: str | None = None,
        input: Any = None,
        expected_output: Any = None,
        metadata: Any = None,
    ) -> Any: ...


def load_cases(scenarios_dir: Path) -> list[DatasetCase]:
    """Load and validate every case file under ``scenarios_dir``."""
    cases: list[DatasetCase] = []
    files = sorted(Path(scenarios_dir).glob("*.yaml"))
    if not files:
        raise PushError(f"no scenario files found under {scenarios_dir}")
    for path in files:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        try:
            cases.append(DatasetCase.model_validate(raw))
        except Exception as exc:  # noqa: BLE001 - report the file, not the traceback
            raise PushError(f"{path.name}: invalid dataset case: {exc}") from exc
    return cases


def _leaked_tool_name(text: str, tool_names: Iterable[str]) -> str | None:
    for name in tool_names:
        if name and _word_match(name, text):
            return name
    return None


def _word_match(tool_name: str, text: str) -> bool:
    import re

    pattern = rf"\b{re.escape(tool_name)}\b"
    return re.search(pattern, text, re.IGNORECASE) is not None


def _oracle_tool_names(case: DatasetCase) -> list[str]:
    names = [tool.name for tool in case.expected_output.required_tools]
    names.extend(case.expected_output.forbidden_tools)
    return names


def _attachment_path(entry: str | AttachmentRef) -> str:
    return entry if isinstance(entry, str) else entry.path


def leak_rule_issue(case: DatasetCase) -> str | None:
    """Return a problem description when a turn text leaks an oracle tool name."""
    tool_names = _oracle_tool_names(case)
    for turn_index, turn in enumerate(case.input.turns):
        leak = _leaked_tool_name(turn.text, tool_names)
        if leak is not None:
            return f"turn {turn_index} text leaks the oracle tool name {leak!r}"
    return None


def validate_cases(
    cases: list[DatasetCase],
    suites_dir: Path | None,
    repo_root: Path,
) -> list[str]:
    """Run the push validation rules; return a list of problem descriptions."""
    issues: list[str] = []

    seen_ids: dict[str, str] = {}
    for case in cases:
        suite = case.metadata.suite
        if case.id in seen_ids:
            issues.append(
                f"case id {case.id!r} is assigned to two datasets: "
                f"{seen_ids[case.id]!r} and {suite!r}"
            )
        seen_ids[case.id] = suite

    for case in cases:
        leak = leak_rule_issue(case)
        if leak is not None:
            issues.append(f"case {case.id}: {leak}")
        for turn in case.input.turns:
            for entry in turn.attachments:
                path = _attachment_path(entry)
                if not path.startswith(_FIXTURES_PREFIX):
                    issues.append(
                        f"case {case.id}: attachment path {path!r} is not under {_FIXTURES_PREFIX}"
                    )
                    continue
                resolved = (repo_root / path).resolve()
                if not resolved.is_file():
                    issues.append(f"case {case.id}: attachment file does not exist: {path!r}")

    if suites_dir is not None:
        suites_path = Path(suites_dir)
        manifests: dict[str, set[str]] = {}
        for manifest_path in sorted(suites_path.glob("*.yaml")):
            manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
            manifests[manifest_path.stem] = set(manifest.get("scenario_ids", []))
        cases_by_suite: dict[str, set[str]] = {}
        for case in cases:
            cases_by_suite.setdefault(case.metadata.suite, set()).add(case.id)
        for suite, manifest_ids in manifests.items():
            case_ids = cases_by_suite.get(suite, set())
            if case_ids != manifest_ids:
                missing = sorted(manifest_ids - case_ids)
                extra = sorted(case_ids - manifest_ids)
                issues.append(
                    f"suite manifest {suite} parity mismatch: "
                    f"manifest-only ids {missing}, case-only ids {extra}"
                )
        issues.extend(
            f"suite {suite} has cases but no manifest"
            for suite in sorted(set(cases_by_suite) - set(manifests))
        )

    return issues


def _resolve_media_type(case: DatasetCase, path: str) -> str | None:
    for entry in case.metadata.attachments:
        if entry.path == path and entry.media_type:
            return entry.media_type
    suffix = Path(path).suffix.lower()
    return _MEDIA_TYPES_BY_SUFFIX.get(suffix)


def build_item(case: DatasetCase, repo_root: Path) -> dict[str, Any]:
    """Build the dataset-item payload, wrapping image attachments as media."""
    from langfuse.media import LangfuseMedia

    turns: list[dict[str, Any]] = []
    for turn in case.input.turns:
        attachments: list[Any] = []
        for entry in turn.attachments:
            path = _attachment_path(entry)
            resolved = (repo_root / path).resolve()
            media_type = _resolve_media_type(case, path)
            if media_type is None:
                raise PushError(f"case {case.id}: cannot determine media type for {path!r}")
            attachments.append(LangfuseMedia(file_path=str(resolved), content_type=media_type))
        turns.append({"text": turn.text, "attachments": attachments})

    metadata: dict[str, Any] = {
        "schema_version": case.metadata.schema_version,
        "title": case.metadata.title,
        "suite": case.metadata.suite,
        "difficulty": case.metadata.difficulty,
        "severity": case.metadata.severity,
        "capabilities": list(case.metadata.capabilities),
        "modalities": list(case.metadata.modalities),
        "execution_profiles": list(case.metadata.execution_profiles),
        "legacy_repetitions": case.metadata.legacy_repetitions,
        # The runner and the item evaluator both read budgets from the item
        # metadata; the dataset schema leaves metadata free-form.
        "budgets": {
            "max_agent_turns": case.metadata.budgets.max_agent_turns,
            "timeout_seconds": case.metadata.budgets.timeout_seconds,
            **(
                {"max_tool_calls": case.metadata.budgets.max_tool_calls}
                if case.metadata.budgets.max_tool_calls is not None
                else {}
            ),
        },
    }
    if case.metadata.source is not None:
        metadata["source"] = case.metadata.source

    item_input: dict[str, Any] = {
        "models": [
            {"alias": model.alias, "catalog_name": model.catalog_name}
            for model in case.input.models
        ],
        "turns": turns,
    }
    if case.input.prefill:
        item_input["prefill"] = [
            message.model_dump(mode="python", exclude_defaults=True)
            for message in case.input.prefill
        ]

    return {
        "id": case.id,
        "input": item_input,
        "expected_output": case.expected_output.model_dump(mode="python", exclude_none=True),
        "metadata": metadata,
    }


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def _ensure_dataset(
    client: _LangfuseClient,
    name: str,
    schemas: tuple[dict[str, Any], dict[str, Any]],
) -> None:
    input_schema_file, expected_output_file = schemas
    try:
        existing = client.get_dataset(name)
    except Exception:  # noqa: BLE001 - SDK error types vary; absence means create
        client.create_dataset(
            name=name,
            input_schema=input_schema_file,
            expected_output_schema=expected_output_file,
        )
        return
    stored_input = getattr(existing, "input_schema", None)
    stored_expected = getattr(existing, "expected_output_schema", None)
    if _canonical(stored_input) != _canonical(input_schema_file) or _canonical(
        stored_expected
    ) != _canonical(expected_output_file):
        raise PushError(
            f"dataset {name!r} schema drift: the stored schemas differ from "
            "langfuse_eval/schemas; refusing to push. Re-create the dataset or "
            "align the schema files."
        )


def push_scenarios(
    scenarios_dir: Path,
    suites_dir: Path | None,
    repo_root: Path | None = None,
    client: _LangfuseClient | None = None,
    dry_run: bool = False,
) -> dict[str, int]:
    """Validate every case, then upsert one dataset per suite (idempotent)."""
    repo_root = Path(repo_root) if repo_root is not None else Path.cwd()
    cases = load_cases(scenarios_dir)

    issues = validate_cases(cases, suites_dir, repo_root)
    if issues:
        for issue in issues:
            print(f"VALIDATION: {issue}")
        raise PushError(
            f"{len(issues)} validation problem(s); nothing was written:\n" + "\n".join(issues)
        )

    by_suite: dict[str, list[DatasetCase]] = {}
    for case in cases:
        by_suite.setdefault(case.metadata.suite, []).append(case)

    if dry_run:
        for suite in sorted(by_suite):
            print(
                f"DRY-RUN would upsert dataset {DATASET_PREFIX}{suite} with "
                f"{len(by_suite[suite])} items: "
                f"{', '.join(case.id for case in by_suite[suite])}"
            )
        return {"written": 0, "datasets": len(by_suite)}

    if client is None:
        from langfuse_eval.langfuse_client import get_client

        client = get_client()

    schemas = (input_schema(), expected_output_schema())
    results: list[tuple[str, str, str]] = []
    for suite in sorted(by_suite):
        dataset_name = f"{DATASET_PREFIX}{suite}"
        _ensure_dataset(client, dataset_name, schemas)
        for case in by_suite[suite]:
            item = build_item(case, repo_root)
            try:
                client.create_dataset_item(
                    dataset_name=dataset_name,
                    id=item["id"],
                    input=item["input"],
                    expected_output=item["expected_output"],
                    metadata=item["metadata"],
                )
                results.append((case.id, dataset_name, "written"))
            except Exception as exc:  # noqa: BLE001 - report and continue
                results.append((case.id, dataset_name, f"FAILED: {exc}"))

    for case_id, dataset_name, status in results:
        print(f"PUSHED {dataset_name}: {case_id}: {status}")
    failed = [row for row in results if row[2] != "written"]
    if failed:
        written = [row for row in results if row[2] == "written"]
        raise PushError(
            f"push failed for {len(failed)} item(s): "
            f"{[row[0] for row in failed]}; {len(written)} item(s) were "
            f"written before the failure: {[row[0] for row in written]}. "
            "Items are idempotent, so a re-run is safe once the underlying "
            "error is fixed."
        )
    return {"written": len(results), "datasets": len(by_suite)}
