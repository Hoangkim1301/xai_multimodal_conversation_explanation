"""Convert the existing evaluation scenarios into the dataset-item schema.

Read-only use of ``evaluation/``: this module imports the existing contracts
models and reads the scenario files; it never writes under ``evaluation/``.

Deviations from the plan's literal mapping table (documented in the plan
report): the old ``setup.attachments`` table is carried verbatim as
``metadata.attachments`` because seven cases declare attachments that no turn
references and seven cases declare them in an order that differs from
first-encounter order, so the lossless round-trip test cannot reconstruct the
table from the turns alone. ``input.turns[].attachments`` still holds resolved
fixture-path strings exactly as the plan describes.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any

import yaml
from pydantic import ConfigDict, Field, ValidationError

from simxai_eval.contracts import (
    OracleSpec,
    ResponseOracle,
    Scenario,
    TurnResponseOracle,
)


class ConvertError(Exception):
    """Raised when a case cannot be converted losslessly."""


class _LenientTurnResponseOracle(TurnResponseOracle):
    """Old response-turn oracle that tolerates the merged ``action`` key."""

    model_config = ConfigDict(extra="allow")


class _LenientResponseOracle(ResponseOracle):
    model_config = ConfigDict(extra="allow")

    turn_expectations: list[_LenientTurnResponseOracle] = Field(default_factory=list)


class _LenientOracleSpec(OracleSpec):
    model_config = ConfigDict(extra="allow")

    response: _LenientResponseOracle = Field(default_factory=_LenientResponseOracle)


class _LenientScenario(Scenario):
    """The existing Scenario with tolerated extra keys at the mapped levels.

    Strictness for unknown keys is enforced separately by the leaf whitelist
    below, which names the offending key in its error message.
    """

    model_config = ConfigDict(extra="allow")

    oracle: _LenientOracleSpec


_CONSUMED_LEAVES: frozenset[str] = frozenset(
    {
        "schema_version",
        "id",
        "title",
        "suite",
        "difficulty",
        "severity",
        "capabilities[]",
        "modalities[]",
        "execution_profiles[]",
        "repetitions",
        "setup.models[].alias",
        "setup.models[].catalog_name",
        "setup.attachments[].alias",
        "setup.attachments[].path",
        "setup.attachments[].media_type",
        "turns[].user.text",
        "turns[].user.attachments[]",
        "turns[].expect.action",
        "oracle.trajectory.required_calls[].name",
        "oracle.trajectory.required_calls[].turn_index",
        "oracle.trajectory.required_calls[].selected_model_id",
        "oracle.trajectory.required_calls[].arguments[].path",
        "oracle.trajectory.required_calls[].arguments[].mode",
        "oracle.trajectory.required_calls[].arguments[].expected",
        "oracle.trajectory.required_calls[].arguments[].tolerance",
        "oracle.trajectory.required_calls[].arguments[].source_path",
        "oracle.trajectory.forbidden_calls[]",
        "oracle.trajectory.require_clarification",
        "oracle.trajectory.forbid_tools_before_clarification",
        "oracle.response.required_fact_paths[]",
        "oracle.response.forbidden_claim_types[]",
        "oracle.response.forbidden_phrases[]",
        "oracle.response.turn_expectations[].turn_index",
        "oracle.response.turn_expectations[].action",
        "oracle.response.turn_expectations[].source_tool",
        "oracle.response.turn_expectations[].required_fact_paths[]",
        "oracle.response.turn_expectations[].forbidden_claim_types[]",
        "oracle.response.turn_expectations[].forbidden_phrases[]",
        "oracle.hard_failures[].kind",
        "oracle.hard_failures[].description",
        "oracle.hard_failures[].evidence[]",
        "budgets.max_agent_turns",
        "budgets.timeout_seconds",
        "budgets.max_tool_calls",
    }
)

# ``expected`` values are arbitrary JSON payloads; they are consumed whole.
_OPAQUE_KEYS = frozenset({"expected"})


def _walk_leaves(node: Any, path: str = ""):
    if isinstance(node, dict):
        for key, value in node.items():
            child = f"{path}.{key}" if path else key
            if key in _OPAQUE_KEYS:
                yield child
                continue
            yield from _walk_leaves(value, child)
    elif isinstance(node, list):
        for item in node:
            yield from _walk_leaves(item, f"{path}[]")
    else:
        yield path


def _plain(value: Any) -> Any:
    return value.value if isinstance(value, Enum) else value


def _check_action_conflicts(raw: dict[str, Any], parsed: Scenario) -> None:
    """Fail when a turn_expectations entry disagrees with the turn's action."""
    entries = raw.get("oracle", {}).get("response", {}).get("turn_expectations", [])
    for index, entry in enumerate(entries):
        action = entry.get("action")
        if action is None:
            continue
        turn_index = entry.get("turn_index")
        if not isinstance(turn_index, int) or not 0 <= turn_index < len(parsed.turns):
            raise ConvertError(
                f"turn_expectations[{index}] defines action {action!r} but "
                f"turn_index {turn_index!r} has no matching turn"
            )
        expected = _plain(parsed.turns[turn_index].expect.action)
        if action != expected:
            raise ConvertError(
                f"turn_expectations[{index}] action {action!r} disagrees with "
                f"turn {turn_index} expect.action {expected!r}"
            )


def _resolve_attachments(parsed: Scenario) -> dict[str, str]:
    table = {fixture.alias: fixture.path for fixture in parsed.setup.attachments}
    return table


def convert_case(raw: dict[str, Any]) -> dict[str, Any]:
    """Map one old-schema scenario dict onto the new dataset-item schema.

    Raises :class:`ConvertError` when any old-schema field has no mapping
    destination, when a turn references an unknown attachment alias, or when a
    turn_expectations action disagrees with the turn's expect.action.
    """
    try:
        parsed = _LenientScenario.model_validate(raw)
    except ValidationError as exc:
        raise ConvertError(f"old-schema validation failed: {exc}") from exc

    _check_action_conflicts(raw, parsed)

    allowed = set(_CONSUMED_LEAVES)
    allowed.add("oracle.response.turn_expectations[].action")
    unmapped = sorted(leaf for leaf in _walk_leaves(raw) if leaf not in allowed)
    if unmapped:
        raise ConvertError(
            f"unmapped old-schema field(s): {', '.join(unmapped)}"
        )

    table = _resolve_attachments(parsed)
    turns: list[dict[str, Any]] = []
    for turn in parsed.turns:
        attachments: list[str] = []
        for alias in turn.user.attachments:
            if alias not in table:
                raise ConvertError(
                    f"turn references unknown attachment alias {alias!r}"
                )
            attachments.append(table[alias])
        turns.append({"text": turn.user.text, "attachments": attachments})

    budgets = parsed.budgets
    metadata: dict[str, Any] = {
        "schema_version": 1,
        "title": parsed.title,
        "suite": parsed.suite,
        "difficulty": _plain(parsed.difficulty),
        "severity": _plain(parsed.severity),
        "capabilities": list(parsed.capabilities),
        "modalities": [_plain(modality) for modality in parsed.modalities],
        "execution_profiles": [
            _plain(profile) for profile in parsed.execution_profiles
        ],
        "budgets": {
            "max_agent_turns": budgets.max_agent_turns,
            "timeout_seconds": budgets.timeout_seconds,
            "max_tool_calls": budgets.max_tool_calls,
        },
        "legacy_repetitions": parsed.repetitions,
        "attachments": [
            entry
            for fixture in parsed.setup.attachments
            for entry in [
                {
                    "alias": fixture.alias,
                    "path": fixture.path,
                    **(
                        {"media_type": fixture.media_type}
                        if fixture.media_type is not None
                        else {}
                    ),
                }
            ]
        ],
    }

    input_block: dict[str, Any] = {
        "models": [
            {"alias": model.alias, "catalog_name": model.catalog_name}
            for model in parsed.setup.models
        ],
        "turns": turns,
    }

    expected_output: dict[str, Any] = {}
    required_tools: list[dict[str, Any]] = []
    raw_calls = raw.get("oracle", {}).get("trajectory", {}).get("required_calls", [])
    for position, call in enumerate(parsed.oracle.trajectory.required_calls):
        raw_call = raw_calls[position] if position < len(raw_calls) else {}
        entry: dict[str, Any] = {"name": call.name}
        if call.turn_index is not None:
            entry["turn_index"] = call.turn_index
        if call.selected_model_id is not None:
            entry["selected_model_id"] = call.selected_model_id
        arguments = []
        for argument in call.arguments:
            item: dict[str, Any] = {"path": argument.path}
            item["mode"] = _plain(argument.mode)
            item["expected"] = argument.expected
            if argument.tolerance is not None:
                item["tolerance"] = argument.tolerance
            if argument.source_path is not None:
                item["source_path"] = argument.source_path
            arguments.append(item)
        if "arguments" in raw_call:
            entry["arguments"] = arguments
        required_tools.append(entry)
    if required_tools:
        expected_output["required_tools"] = required_tools
    forbidden = list(parsed.oracle.trajectory.forbidden_calls)
    if forbidden:
        expected_output["forbidden_tools"] = forbidden
    clarification: dict[str, Any] = {}
    if parsed.oracle.trajectory.require_clarification:
        clarification["require_clarification"] = True
    if parsed.oracle.trajectory.forbid_tools_before_clarification:
        clarification["forbid_tools_before_clarification"] = True
    if clarification:
        expected_output["clarification"] = clarification

    response = parsed.oracle.response
    raw_response = raw.get("oracle", {}).get("response", {})
    response_out: dict[str, Any] = {}
    # Presence-mirrored keys: an explicit empty list in the old schema must
    # survive the round trip, so emit the key exactly when the old file has it.
    if "required_fact_paths" in raw_response:
        response_out["required_fact_paths"] = list(response.required_fact_paths)
    if "forbidden_claim_types" in raw_response:
        response_out["forbidden_claim_types"] = list(response.forbidden_claim_types)
    if "forbidden_phrases" in raw_response:
        response_out["forbidden_phrases"] = list(response.forbidden_phrases)
    turn_expectations: list[dict[str, Any]] = []
    raw_turn_expectations = raw_response.get("turn_expectations", [])
    for position, expectation in enumerate(response.turn_expectations):
        if expectation.turn_index >= len(parsed.turns):
            raise ConvertError(
                f"turn_expectations entry turn_index {expectation.turn_index} "
                f"has no matching turn (case has {len(parsed.turns)} turns)"
            )
        raw_entry = raw_turn_expectations[position] if position < len(raw_turn_expectations) else {}
        entry = {"turn_index": expectation.turn_index}
        entry["action"] = _plain(parsed.turns[expectation.turn_index].expect.action)
        if expectation.source_tool is not None:
            entry["source_tool"] = expectation.source_tool
        if "required_fact_paths" in raw_entry:
            entry["required_fact_paths"] = list(expectation.required_fact_paths)
        if "forbidden_claim_types" in raw_entry:
            entry["forbidden_claim_types"] = list(expectation.forbidden_claim_types)
        if "forbidden_phrases" in raw_entry:
            entry["forbidden_phrases"] = list(expectation.forbidden_phrases)
        turn_expectations.append(entry)
    covered = {entry["turn_index"] for entry in turn_expectations}
    for index, turn in enumerate(parsed.turns):
        if index not in covered:
            turn_expectations.append(
                {"turn_index": index, "action": _plain(turn.expect.action)}
            )
    if turn_expectations:
        response_out["turn_expectations"] = turn_expectations
    if response_out:
        expected_output["response"] = response_out

    hard_failures = [
        entry
        for failure in parsed.oracle.hard_failures
        for entry in [
            {
                "kind": failure.kind,
                "description": failure.description,
                **({"evidence": list(failure.evidence)} if failure.evidence else {}),
            }
        ]
    ]
    raw_oracle = raw.get("oracle", {})
    if "hard_failures" in raw_oracle:
        expected_output["hard_failures"] = hard_failures

    return {
        "id": parsed.id,
        "input": input_block,
        "expected_output": expected_output,
        "metadata": metadata,
    }


def inverse_case(new: dict[str, Any]) -> dict[str, Any]:
    """Project a new-schema case dict back onto the old schema, losslessly."""
    metadata = new["metadata"]
    table = metadata.get("attachments", [])
    by_path = {entry["path"]: entry["alias"] for entry in table}

    turn_expectations = (
        new.get("expected_output", {}).get("response", {}).get("turn_expectations", [])
    )
    actions_by_index: dict[int, str] = {}
    for entry in turn_expectations:
        index = entry["turn_index"]
        action = entry.get("action")
        if index in actions_by_index and actions_by_index[index] != action:
            raise ConvertError(
                f"inverse: turn_expectations entries for turn {index} disagree on action"
            )
        actions_by_index[index] = action

    turns: list[dict[str, Any]] = []
    for index, turn in enumerate(new["input"]["turns"]):
        if index not in actions_by_index:
            raise ConvertError(f"inverse: no turn_expectations entry for turn {index}")
        aliases = []
        for attachment in turn.get("attachments", []):
            if attachment not in by_path:
                raise ConvertError(
                    f"inverse: attachment path {attachment!r} is not in the alias table"
                )
            aliases.append(by_path[attachment])
        turns.append(
            {
                "user": {
                    "text": turn["text"],
                    "attachments": aliases,
                },
                "expect": {"action": actions_by_index[index]},
            }
        )

    required_calls: list[dict[str, Any]] = []
    for tool in new.get("expected_output", {}).get("required_tools", []):
        entry: dict[str, Any] = {"name": tool["name"]}
        if tool.get("turn_index") is not None:
            entry["turn_index"] = tool["turn_index"]
        if tool.get("selected_model_id") is not None:
            entry["selected_model_id"] = tool["selected_model_id"]
        arguments = []
        for argument in tool.get("arguments", []):
            item: dict[str, Any] = {"path": argument["path"]}
            if "mode" in argument:
                item["mode"] = argument["mode"]
            if "expected" in argument:
                item["expected"] = argument["expected"]
            if argument.get("tolerance") is not None:
                item["tolerance"] = argument["tolerance"]
            if argument.get("source_path") is not None:
                item["source_path"] = argument["source_path"]
            arguments.append(item)
        if "arguments" in tool:
            entry["arguments"] = arguments
        required_calls.append(entry)

    expected_output = new["expected_output"]
    trajectory: dict[str, Any] = {"required_calls": required_calls}
    forbidden_tools = expected_output.get("forbidden_tools", [])
    if forbidden_tools:
        trajectory["forbidden_calls"] = list(forbidden_tools)
    clarification = expected_output.get("clarification", {})
    if clarification.get("require_clarification"):
        trajectory["require_clarification"] = True
    if clarification.get("forbid_tools_before_clarification"):
        trajectory["forbid_tools_before_clarification"] = True

    oracle: dict[str, Any] = {"trajectory": trajectory}
    response_in = expected_output.get("response", {})
    response: dict[str, Any] = {}
    # Presence-mirrored keys: emit exactly when the new case has the key.
    if "required_fact_paths" in response_in:
        response["required_fact_paths"] = list(response_in["required_fact_paths"])
    if "forbidden_claim_types" in response_in:
        response["forbidden_claim_types"] = list(response_in["forbidden_claim_types"])
    if "forbidden_phrases" in response_in:
        response["forbidden_phrases"] = list(response_in["forbidden_phrases"])
    rebuilt_turn_expectations: list[dict[str, Any]] = []
    for entry in turn_expectations:
        extra = {
            key: value
            for key, value in entry.items()
            if key not in ("turn_index", "action")
        }
        if not extra:
            continue
        item: dict[str, Any] = {"turn_index": entry["turn_index"]}
        if entry.get("source_tool") is not None:
            item["source_tool"] = entry["source_tool"]
        if "required_fact_paths" in entry:
            item["required_fact_paths"] = list(entry["required_fact_paths"])
        if "forbidden_claim_types" in entry:
            item["forbidden_claim_types"] = list(entry["forbidden_claim_types"])
        if "forbidden_phrases" in entry:
            item["forbidden_phrases"] = list(entry["forbidden_phrases"])
        rebuilt_turn_expectations.append(item)
    if rebuilt_turn_expectations:
        response["turn_expectations"] = rebuilt_turn_expectations
    if response:
        oracle["response"] = response
    hard_failures = [
        entry
        for failure in expected_output.get("hard_failures", [])
        for entry in [
            {
                "kind": failure["kind"],
                "description": failure["description"],
                **(
                    {"evidence": list(failure["evidence"])}
                    if failure.get("evidence")
                    else {}
                ),
            }
        ]
    ]
    if "hard_failures" in expected_output:
        oracle["hard_failures"] = hard_failures

    budgets_in = metadata["budgets"]
    budgets: dict[str, Any] = {
        "max_agent_turns": budgets_in["max_agent_turns"],
        "timeout_seconds": budgets_in["timeout_seconds"],
    }
    if budgets_in.get("max_tool_calls") is not None:
        budgets["max_tool_calls"] = budgets_in["max_tool_calls"]

    return {
        "schema_version": 1,
        "id": new["id"],
        "title": metadata["title"],
        "suite": metadata["suite"],
        "difficulty": metadata["difficulty"],
        "severity": metadata["severity"],
        "capabilities": list(metadata["capabilities"]),
        "modalities": list(metadata["modalities"]),
        "execution_profiles": list(metadata["execution_profiles"]),
        "repetitions": metadata["legacy_repetitions"],
        "setup": {
            "models": [
                {
                    "alias": model["alias"],
                    "catalog_name": model["catalog_name"],
                }
                for model in new["input"]["models"]
            ],
            "attachments": [
                {
                    "alias": entry["alias"],
                    "path": entry["path"],
                    **(
                        {"media_type": entry["media_type"]}
                        if entry.get("media_type") is not None
                        else {}
                    ),
                }
                for entry in table
            ],
        },
        "turns": turns,
        "oracle": oracle,
        "budgets": budgets,
    }


def run_convert(
    cases_dir: Path,
    out_dir: Path,
    suites_dir: Path | None = None,
    suites_out: Path | None = None,
) -> dict[str, int]:
    """Convert every case file and copy the case-backed suite manifests.

    Aggregate manifests (``nightly``, ``release``) are skipped on purpose:
    their scenario ids overlap the per-suite datasets and the Langfuse
    project-unique item-id rule would reject them.
    """
    files = sorted(Path(cases_dir).glob("*.yaml"))
    if not files:
        raise ConvertError(f"no scenario files found under {cases_dir}")
    converted: list[tuple[str, dict[str, Any]]] = []
    for path in files:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        try:
            new = convert_case(raw)
        except ConvertError as exc:
            raise ConvertError(f"{path.name}: {exc}") from exc
        converted.append((path.name, new))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, new in converted:
        out_path = out_dir / name
        out_path.write_text(
            yaml.safe_dump(new, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        print(f"converted {name} -> {out_path} (id={new['id']})")

    if suites_dir is None or suites_out is None:
        return {"cases": len(converted), "suites": 0}

    suites_out = Path(suites_out)
    suites_out.mkdir(parents=True, exist_ok=True)
    referenced = sorted({new["metadata"]["suite"] for _, new in converted})
    skipped = [
        path.stem
        for path in sorted(Path(suites_dir).glob("*.yaml"))
        if path.stem not in referenced
    ]
    if skipped:
        print(f"skipped aggregate suites (not converted): {', '.join(skipped)}")
    ids_by_suite: dict[str, set[str]] = {}
    for _, new in converted:
        ids_by_suite.setdefault(new["metadata"]["suite"], set()).add(new["id"])
    for suite in referenced:
        source = Path(suites_dir) / f"{suite}.yaml"
        if not source.is_file():
            raise ConvertError(f"missing suite manifest for {suite}")
        manifest = yaml.safe_load(source.read_text(encoding="utf-8"))
        listed = set(manifest.get("scenario_ids", []))
        if listed != ids_by_suite[suite]:
            raise ConvertError(
                f"suite manifest {suite} lists {len(listed)} ids but "
                f"{len(ids_by_suite[suite])} cases belong to the suite"
            )
        out_manifest: dict[str, Any] = {
            "schema_version": manifest.get("schema_version", 1),
            "name": manifest["name"],
            "scenario_ids": manifest["scenario_ids"],
        }
        if "required_difficulty_counts" in manifest:
            out_manifest["required_difficulty_counts"] = manifest[
                "required_difficulty_counts"
            ]
        out_manifest["source"] = "converted"
        (suites_out / f"{suite}.yaml").write_text(
            yaml.safe_dump(out_manifest, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        print(f"converted suite manifest {suite} ({len(manifest['scenario_ids'])} ids)")
    return {"cases": len(converted), "suites": len(referenced)}
