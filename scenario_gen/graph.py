"""LangGraph control flow: preflight -> load_profile -> plan -> case loop -> emit.

Deterministic code owns the flow. The agent only writes text inside ``process_case``.
"""

from __future__ import annotations

import hashlib
import logging
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from . import checks, emit
from .backends import ASK, Backend
from .ground_truth import _tools, resolve
from .plan import CaseSpec, plan
from .profile import ModelProfile, UnsupportedModel, load_profile
from .shapes import load_seed_shapes

logger = logging.getLogger(__name__)
MAX_ATTEMPTS = 2  # first try plus one retry


@dataclass
class Config:
    models: list[str]
    out: Path
    backend: Backend
    validator: Any
    count: int | None = None
    per_model: int | None = None
    seeds: list[Path] = field(default_factory=list)
    rng_seed: int = 13
    dry_run: bool = False


class State(TypedDict, total=False):
    profiles: dict[str, ModelProfile]
    specs: list[CaseSpec]
    position: int
    accepted: list[str]
    dropped: list[dict[str, Any]]
    funnel: dict[str, int]
    skipped_models: list[str]


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        return "unknown"


def meta_dir(out: Path) -> Path:
    """Plan, references, funnel, manifest: next to the run folder, not inside it."""
    return out.parent / f"{out.name}.meta"


def generation_payload(spec: CaseSpec, profile: ModelProfile, feedback: str | None) -> dict:
    facts = checks.turn_facts(spec)
    turns = []
    for i, (t, f) in enumerate(zip(spec.turns, facts, strict=True)):
        entry: dict[str, Any] = {"ask": ASK[t.intent], "facts": f}
        if t.label:
            entry["label"] = t.label
        if t.missing:
            entry["withhold"] = t.missing
        if t.instance is not None and not f and t.intent != "out_of_scope":
            entry["same_record"] = True
        entry["intent"] = t.intent  # used by the stub backend only; real prompts drop it
        turns.append(entry)
    payload: dict[str, Any] = {
        "model": {"name": profile.name, "labels": profile.classes,
                  "features": profile.feature_names},
        "turns": turns,
    }
    if feedback:
        payload["feedback"] = feedback
    return payload


def build_graph(cfg: Config):
    out = cfg.out  # holds only the scenario YAML files
    meta = meta_dir(out)
    note = (f"agent={cfg.backend.name}, validator={cfg.validator.name}, "
            f"rng_seed={cfg.rng_seed}, commit={_git_commit()[:8]}"
            + (", DRY RUN" if cfg.dry_run else ""))

    def preflight(state: State) -> State:
        if not cfg.models:
            raise SystemExit("preflight: no models selected")
        if cfg.dry_run is False and cfg.validator.name == "stub":
            raise SystemExit("preflight: no validator LLM (set VALIDATOR_LLM_* or LLM_*)")
        return {"funnel": {}, "accepted": [], "dropped": [], "position": 0,
                "skipped_models": []}

    def load_profiles(state: State) -> State:
        profiles, skipped = {}, []
        for name in cfg.models:
            try:
                profiles[name] = load_profile(name)
            except UnsupportedModel as exc:
                logger.warning("skipping %s", exc)
                skipped.append(str(exc))
        if not profiles:
            raise SystemExit("no usable models: " + "; ".join(skipped))
        return {"profiles": profiles, "skipped_models": skipped}

    def make_plan(state: State) -> State:
        specs = plan(
            list(state["profiles"].values()), load_seed_shapes(cfg.seeds),
            cfg.count, cfg.per_model, cfg.rng_seed,
        )
        emit.write_json(meta / "plan.json", [s.to_json() for s in specs])
        return {"specs": specs}

    def process_case(state: State) -> State:
        spec = state["specs"][state["position"]]
        profile = state["profiles"][spec.model]
        funnel = dict(state["funnel"])
        funnel["planned"] = funnel.get("planned", 0) + 1
        resolve(spec, profile)
        feedback, last_results, turns, reference = None, {}, [], ""
        tool_names = set(_tools())
        for attempt in range(MAX_ATTEMPTS):
            try:
                turns = cfg.backend.turns(generation_payload(spec, profile, feedback))
                reference = cfg.backend.reference(_reference_payload(spec, turns))
            except Exception as exc:
                last_results = {"agent": {"passed": False, "reason": str(exc)[:300]}}
                feedback = f"agent call failed: {exc}"
                continue
            case = emit.build_case(spec, profile, turns)
            last_results = checks.run_checks(
                spec, profile, turns, reference, case, cfg.validator, tool_names
            )
            problems = checks.failed(last_results)
            if not problems:
                break
            feedback = "; ".join(problems)
        for name, r in last_results.items():
            if r["passed"]:
                funnel[name] = funnel.get(name, 0) + 1
        accepted, dropped = list(state["accepted"]), list(state["dropped"])
        if checks.failed(last_results):
            dropped.append({"key": spec.key, "id": emit.case_id(spec),
                            "reasons": checks.failed(last_results)})
        else:
            case = emit.build_case(spec, profile, turns)
            emit.write_case(out, spec, case, reference, note)
            accepted.append(case["id"])
            funnel["accepted"] = funnel.get("accepted", 0) + 1
        return {"funnel": funnel, "accepted": accepted, "dropped": dropped,
                "position": state["position"] + 1}

    def more(state: State) -> str:
        return "process_case" if state["position"] < len(state["specs"]) else "finish"

    def finish(state: State) -> State:
        emit.write_json(meta / "funnel.json", state["funnel"])
        emit.write_json(meta / "dropped.json", state["dropped"])
        profiles = state["profiles"]
        # Suite manifest in the layout `simxai-langfuse-eval push --suites` reads.
        suites = meta / "suites"
        suites.mkdir(parents=True, exist_ok=True)
        (suites / "generated.yaml").write_text(
            "schema_version: 1\nname: generated\nscenario_ids:\n"
            + "".join(f"- {i}\n" for i in sorted(state["accepted"]))
            + "source: scenario_gen\n",
            encoding="utf-8",
        )
        emit.write_json(meta / "manifest.json", {
            "git_commit": _git_commit(),
            "rng_seed": cfg.rng_seed,
            "dry_run": cfg.dry_run,
            "backend": cfg.backend.name,
            "validator": cfg.validator.name,
            "seeds": [
                {"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()[:16]}
                for p in cfg.seeds
            ] or "no seeds",
            "models": {n: {"model_id": p.model_id, "file_hash": p.file_hash}
                       for n, p in profiles.items()},
            "skipped_models": state["skipped_models"],
            "prompts": {
                f.name: hashlib.sha256(f.read_bytes()).hexdigest()[:16]
                for f in (Path(__file__).parent / "prompts").glob("*.md")
            },
            "funnel": state["funnel"],
            "planned": len(state["specs"]),
            "accepted": len(state["accepted"]),
            "dropped": len(state["dropped"]),
        })
        return {}

    g = StateGraph(State)
    g.add_node("preflight", preflight)
    g.add_node("load_profile", load_profiles)
    g.add_node("plan", make_plan)
    g.add_node("process_case", process_case)
    g.add_node("finish", finish)
    g.add_edge(START, "preflight")
    g.add_edge("preflight", "load_profile")
    g.add_edge("load_profile", "plan")
    g.add_conditional_edges("plan", more, ["process_case", "finish"])
    g.add_conditional_edges("process_case", more, ["process_case", "finish"])
    g.add_edge("finish", END)
    return g.compile()


def _reference_payload(spec: CaseSpec, turns: list[str]) -> dict[str, Any]:
    last = spec.turns[-1]
    return {
        "user_turns": turns,
        "turns": [{
            "intent": last.intent,
            "withhold": last.missing,
            "result": last.result,
        }],
    }
