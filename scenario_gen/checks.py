"""Executable checks per case. Each returns (passed, reason); the funnel counts them separately."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from .plan import CaseSpec
from .profile import ModelProfile
from .shapes import INSTANCE_INTENTS, LABEL_ARG, TOOL_INTENTS

NUM = re.compile(r"-?\d+(?:\.\d+)?")
CHECKS = ["schema", "slots_present", "refs_exist", "no_leak", "tool_executes", "round_trip",
          "reference_grounded"]


def turn_facts(spec: CaseSpec) -> list[dict[str, Any]]:
    """What the generator must state per turn. Later turns on the same record stay empty."""
    seen = False
    out = []
    for t in spec.turns:
        facts: dict[str, Any] = {}
        if t.instance is not None and t.intent != "out_of_scope":
            if not seen:
                facts = dict(t.instance)
                seen = True
        out.append(facts)
    return out


def _binary(profile: ModelProfile, name: str) -> bool:
    values = {r[name] for r in profile.pool}
    return values <= {0, 1, True, False}


def _fmt(v: Any) -> str:
    return str(int(v)) if isinstance(v, float) and v == int(v) else str(v)


def check_slots(spec: CaseSpec, profile: ModelProfile, turns: list[str]) -> tuple[bool, str]:
    if len(turns) != len(spec.turns):
        return False, f"expected {len(spec.turns)} turns, got {len(turns)}"
    numeric = {f["name"] for f in profile.features if f["dtype"] in ("int", "float")}
    for text, t, facts in zip(turns, spec.turns, turn_facts(spec), strict=True):
        low = text.lower()
        allowed = {_fmt(v) for v in facts.values()} | set(NUM.findall(str(t.label or "")))
        for name, value in facts.items():
            if name in numeric and not _binary(profile, name) and _fmt(value) not in text:
                return False, f"value {_fmt(value)} of {name} missing from turn"
        if t.label and t.label.lower() not in low:
            return False, f"label {t.label} missing from turn"
        extra = [n for n in NUM.findall(text) if n not in allowed]
        if extra:
            return False, f"numbers not in the spec: {extra}"
        for name in t.missing:
            hidden = (t.instance or {}).get(name)
            full = next((r for r in profile.pool if r.items() >= (t.instance or {}).items()), {})
            hidden = full.get(name)
            if hidden is not None and str(hidden).lower() in low and len(str(hidden)) > 2:
                return False, f"withheld value of {name} appears in turn"
    return True, ""


def check_refs(spec: CaseSpec, profile: ModelProfile) -> tuple[bool, str]:
    names = set(profile.feature_names)
    for t in spec.turns:
        bad = set(t.instance or {}) - names
        if bad:
            return False, f"unknown features {sorted(bad)}"
        if t.label and t.label not in profile.classes:
            return False, f"unknown label {t.label}"
    return True, ""


def check_leak(turns: list[str], tool_names: set[str]) -> tuple[bool, str]:
    for text in turns:
        low = text.lower()
        for name in tool_names:
            if name in low or name.replace("_", " ") in low:
                return False, f"turn mentions tool {name}"
    return True, ""


def check_executes(spec: CaseSpec) -> tuple[bool, str]:
    for t in spec.turns:
        if t.intent in TOOL_INTENTS and (t.error or t.result is None):
            return False, t.error or "no tool result"
    return True, ""


def check_round_trip(spec: CaseSpec, turns: list[str], profile: ModelProfile, validator) -> tuple[bool, str]:
    expected = [
        {"intent": t.intent, "label": t.label} for t in spec.turns
    ]
    try:
        got = validator.recover(turns, profile.excerpt(), expected)
    except Exception as exc:
        return False, f"validator failed: {exc}"
    if len(got) != len(expected):
        return False, "validator returned a different number of turns"
    for i, (g, e) in enumerate(zip(got, expected, strict=True)):
        if g["intent"] != e["intent"]:
            return False, f"turn {i}: read intent {g['intent']}, expected {e['intent']}"
        if e["label"] and (g.get("label") or "").lower() != e["label"].lower():
            return False, f"turn {i}: read label {g.get('label')}, expected {e['label']}"
    return True, ""


def _numbers(obj: Any, out: list[float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        out.append(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            _numbers(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _numbers(v, out)
    elif isinstance(obj, str):
        out.extend(float(n) for n in NUM.findall(obj))


def check_reference(spec: CaseSpec, turns: list[str], reference: str) -> tuple[bool, str]:
    known: list[float] = []
    _numbers([t.result for t in spec.turns], known)
    _numbers([t.instance for t in spec.turns], known)
    _numbers(turns, known)
    for raw in NUM.findall(reference):
        x = float(raw)
        ok = any(
            math.isclose(x, k, abs_tol=0.006) or math.isclose(x, k * 100, abs_tol=0.6)
            for k in known
        )
        if not ok:
            return False, f"number {raw} not in the tool result"
    return True, ""


def run_checks(
    spec: CaseSpec, profile: ModelProfile, turns: list[str], reference: str,
    case: dict[str, Any], validator, tool_names: set[str],
) -> dict[str, dict[str, Any]]:
    from langfuse_eval.scenario import DatasetCase

    def schema() -> tuple[bool, str]:
        try:
            DatasetCase.model_validate(case)
        except Exception as exc:
            return False, str(exc)[:300]
        return True, ""

    results = {
        "schema": schema(),
        "slots_present": check_slots(spec, profile, turns),
        "refs_exist": check_refs(spec, profile),
        "no_leak": check_leak(turns, tool_names),
        "tool_executes": check_executes(spec),
        "round_trip": check_round_trip(spec, turns, profile, validator),
        "reference_grounded": check_reference(spec, turns, reference),
    }
    return {k: {"passed": ok, "reason": why} for k, (ok, why) in results.items()}


def failed(results: dict[str, dict[str, Any]]) -> list[str]:
    return [f"{k}: {v['reason']}" for k, v in results.items() if not v["passed"]]
