"""Specs and JSONL patches (the ``generative-frame`` spec format, see docs/adr/0009).

A spec is ``{"root": id, "elements": {id: element}, "state": {...}}``. The model writes it as
RFC 6902 JSON Patch operations, one per line. A line may also hold a list of operations or a
whole spec. A malformed line is skipped and reported; the rest still applies.
"""

import copy
import json
from typing import Any

import jsonpatch

Issue = dict[str, Any]

MAX_SPEC_CHARS = 400_000
"""Largest JSON size of a spec we keep; a bigger one is refused."""


def empty_spec() -> dict[str, Any]:
    return {"root": "", "elements": {}, "state": {}}


def _issue(code: str, message: str, path: str = "", severity: str = "error") -> Issue:
    return {"code": code, "severity": severity, "path": path, "message": message}


def apply_patch_lines(spec: dict[str, Any], source: str) -> tuple[dict[str, Any], list[Issue]]:
    """Apply the JSONL ``source`` onto ``spec`` and return the new spec and the issues.

    Never raises on model output: a bad line becomes an ``invalid-patch`` issue.
    """
    issues: list[Issue] = []
    current = copy.deepcopy(spec)
    for number, raw in enumerate(source.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("```"):
            continue
        try:
            value = json.loads(line)
        except ValueError:
            issues.append(_issue("invalid-patch", f"Line {number} is not valid JSON; skipped."))
            continue
        if isinstance(value, dict) and ("root" in value or "elements" in value):
            current = _whole_spec(value)
            continue
        operations = value if isinstance(value, list) else [value]
        for operation in operations:
            current = _apply_operation(current, operation, number, issues)
    return current, issues


def _whole_spec(value: dict[str, Any]) -> dict[str, Any]:
    return {
        "root": value.get("root", ""),
        "elements": value.get("elements") or {},
        "state": value.get("state") or {},
    }


def _apply_operation(
    spec: dict[str, Any], operation: Any, number: int, issues: list[Issue]
) -> dict[str, Any]:
    if not isinstance(operation, dict) or "op" not in operation or "path" not in operation:
        issues.append(_issue("invalid-patch", f"Line {number} is not a patch operation; skipped."))
        return spec
    path = str(operation["path"])
    try:
        return jsonpatch.JsonPatch([operation]).apply(spec)
    except Exception as exc:  # JsonPatchException, JsonPointerException, KeyError, TypeError
        issues.append(
            _issue("invalid-patch", f"Line {number} ({operation['op']} {path}): {exc}", path)
        )
        return spec


def build_spec(
    previous: dict[str, Any] | None, patches: str, spec: dict[str, Any] | None
) -> tuple[dict[str, Any], list[Issue]]:
    """The spec after a ``render_spec`` call: ``spec`` replaces the old one, then ``patches``."""
    base = _whole_spec(spec) if isinstance(spec, dict) else (previous or empty_spec())
    if not patches:
        return copy.deepcopy(base), []
    return apply_patch_lines(base, patches)


def spec_is_too_large(spec: dict[str, Any]) -> bool:
    return len(json.dumps(spec, ensure_ascii=False)) > MAX_SPEC_CHARS
