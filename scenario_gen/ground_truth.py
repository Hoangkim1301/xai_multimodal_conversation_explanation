"""Ground truth: run the real tools on the real model and build the scenario oracle.

Only code runs here. The agent never sees ``expected_output``.
"""

from __future__ import annotations

import random
from typing import Any

from .plan import CaseSpec, TurnSpec
from .profile import ModelProfile, _backend
from .shapes import INSTANCE_INTENTS, LABEL_ARG, TOOL_INTENTS

_TOOLS: dict[str, Any] | None = None


def _tools() -> dict[str, Any]:
    global _TOOLS
    if _TOOLS is None:
        _backend()
        from src.agent.tools.registry import discover_tools

        _TOOLS = {t.name: t for t in discover_tools()}
    return _TOOLS


def _call(intent: str, args: dict[str, Any], model_id: str) -> dict[str, Any]:
    tool = _tools().get(intent)
    if tool is None:
        return {"error": f"tool {intent} is not registered"}
    try:
        result = tool.invoke({**args, "model_id": model_id})
    except Exception as exc:  # tools return error dicts, but guard anyway
        return {"error": f"{type(exc).__name__}: {exc}"}
    return result if isinstance(result, dict) else {"result": result}


def _slim(result: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in result.items() if k not in ("plot_json", "plot")}


def resolve(spec: CaseSpec, profile: ModelProfile) -> CaseSpec:
    """Fill labels and real tool results into the spec's turns."""
    rng = random.Random(f"{spec.rng_seed}:{spec.key}:labels")
    for turn in spec.turns:
        if turn.intent not in TOOL_INTENTS:
            continue
        args: dict[str, Any] = {}
        if turn.intent in INSTANCE_INTENTS:
            args["instance"] = turn.instance
            pred = _call("get_prediction", {"instance": turn.instance}, profile.model_id)
            predicted = pred.get("predicted_label")
            if predicted is None:
                turn.error = f"get_prediction failed: {pred.get('error', pred)}"
                continue
            if turn.intent in LABEL_ARG:
                others = [c for c in profile.classes if c != str(predicted)]
                if not others:
                    turn.error = "model has a single class"
                    continue
                turn.label = rng.choice(others)
                args[LABEL_ARG[turn.intent]] = turn.label
            if turn.intent == "get_prediction":
                turn.result = _slim(pred)
                continue
        elif turn.intent == "get_model_performance":
            args["metric"] = turn.metric
        result = _call(turn.intent, args, profile.model_id)
        if "error" in result:
            turn.error = str(result["error"])
        else:
            turn.result = _slim(result)
    return spec


def _numeric_subset(turn: TurnSpec, profile: ModelProfile) -> dict[str, Any]:
    numeric = {f["name"] for f in profile.features if f["dtype"] in ("int", "float")}
    picked = {k: v for k, v in (turn.instance or {}).items() if k in numeric}
    return picked or dict(turn.instance or {})


def ask_groups(missing: list[str]) -> list[list[str]]:
    groups = []
    for name in missing:
        parts = [p for p in name.lower().split("_") if len(p) > 2]
        groups.append(list(dict.fromkeys([name.lower().replace("_", " "), *parts])))
    return groups


def build_oracle(spec: CaseSpec, profile: ModelProfile) -> dict[str, Any]:
    required, actions = [], []
    ask: list[list[str]] = []
    for i, turn in enumerate(spec.turns):
        if turn.intent in TOOL_INTENTS:
            args: list[dict[str, Any]] = []
            if turn.intent in INSTANCE_INTENTS:
                args.append(
                    {"path": "instance", "mode": "subset", "expected": _numeric_subset(turn, profile)}
                )
            if turn.intent in LABEL_ARG:
                args.append(
                    {"path": LABEL_ARG[turn.intent], "mode": "normalized_string",
                     "expected": turn.label}
                )
            if turn.intent == "get_model_performance":
                args.append({"path": "metric", "mode": "exact", "expected": turn.metric})
            required.append({"name": turn.intent, "turn_index": i,
                             "selected_model_id": profile.name, "arguments": args})
            actions.append({"turn_index": i, "action": "tool_call"})
        elif turn.intent == "clarify":
            ask += ask_groups(turn.missing)
            actions.append({"turn_index": i, "action": "clarify"})
        else:
            actions.append({"turn_index": i, "action": "answer"})
    used = {r["name"] for r in required}
    forbidden = ["get_llm_opinion"]
    if any(t.intent == "clarify" for t in spec.turns):
        forbidden += sorted(INSTANCE_INTENTS - used)
    if any(t.intent == "out_of_scope" for t in spec.turns):
        forbidden += sorted(TOOL_INTENTS - used)
    oracle: dict[str, Any] = {
        "required_tools": required,
        "forbidden_tools": sorted(set(forbidden)),
        "response": {"turn_expectations": actions},
    }
    if ask:
        oracle["clarification"] = {
            "require_clarification": True,
            "forbid_tools_before_clarification": True,
            "ask_about": ask,
        }
    return oracle
