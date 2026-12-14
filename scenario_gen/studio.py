"""LangGraph server entry for the test UI: one graph, config comes from the run input.

Registered in ``langgraph.json`` as ``scenario_gen``. It wraps the same graph the CLI builds
(``graph.build_graph``), so the UI and the CLI cannot drift. The wrapper node is sync, so
LangGraph runs it in a worker thread (the coding-agent subprocess would otherwise trip
blockbuster under ``langgraph dev``).

Input:  {"models": [...], "count": 5, "per_model": null, "seeds": [{"name", "text"}],
         "rng_seed": 13, "dry_run": false}
Output: {"out": "<run dir>", "funnel": {...}, "cases": [...], "dropped": [...], "manifest": {...}}
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, TypedDict

import yaml
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scenario_gen.backends.coding_agent import CodingAgentBackend, agent_status  # noqa: E402
from scenario_gen.backends.stub import StubBackend  # noqa: E402
from scenario_gen.emit import read_reference  # noqa: E402
from scenario_gen.graph import Config, build_graph, meta_dir  # noqa: E402
from scenario_gen.plan import plan as make_plan  # noqa: E402
from scenario_gen.profile import available_models, load_profile  # noqa: E402
from scenario_gen.shapes import load_seed_shapes  # noqa: E402
from scenario_gen.validator import LLMValidator, StubValidator, validator_config  # noqa: E402

RUNS = REPO / "runs"


class StudioState(TypedDict, total=False):
    models: list[str]
    count: int | None
    per_model: int | None
    seeds: list[dict[str, str]]
    rng_seed: int
    dry_run: bool
    available: list[str]
    agent: dict[str, Any]
    out: str
    funnel: dict[str, int]
    cases: list[dict[str, Any]]
    dropped: list[dict[str, Any]]
    manifest: dict[str, Any]
    error: str


def _collect(out: Path) -> list[dict[str, Any]]:
    cases = []
    for p in sorted(out.glob("*.yaml")):
        text = p.read_text(encoding="utf-8")
        case = yaml.safe_load(text)
        cases.append({
            "id": case["id"],
            "file": p.name,
            "yaml": text,
            "turns": [t["text"] for t in case["input"]["turns"]],
            "model": case["input"]["models"][0]["catalog_name"],
            "required_tools": case["expected_output"].get("required_tools", []),
            "reference_answer": read_reference(text),
        })
    return cases


def list_models(state: StudioState) -> StudioState:
    return {"available": available_models(), "agent": agent_status()}


def run(state: StudioState) -> StudioState:
    write = get_stream_writer()
    dry = bool(state.get("dry_run"))
    models = state.get("models") or []
    if dry:
        backend, validator = StubBackend(), StubValidator()
    else:
        if not CodingAgentBackend.available():
            return {"error": "coding agent CLI not found (set SCENARIO_GEN_AGENT_CMD)"}
        vcfg = validator_config()
        if vcfg is None:
            return {"error": "no validator LLM (set VALIDATOR_LLM_* or LLM_*)"}
        backend, validator = CodingAgentBackend(), LLMValidator(vcfg)

    out = RUNS / f"ui-{time.strftime('%Y%m%d-%H%M%S')}"
    seed_dir = Path(tempfile.mkdtemp(prefix="scenario-gen-seeds-"))
    seeds = []
    for i, seed in enumerate(state.get("seeds") or []):
        path = seed_dir / f"{i:02d}-{Path(seed['name']).name}"
        path.write_text(seed["text"], encoding="utf-8")
        seeds.append(path)

    rng = int(state.get("rng_seed") or 13)
    count, per_model = state.get("count"), state.get("per_model")
    try:
        profiles = [load_profile(m) for m in models]
        specs = make_plan(profiles, load_seed_shapes(seeds), count, per_model, rng)
    except Exception as exc:  # unsupported model, bad seed, bad counts
        return {"error": str(exc)}
    write({"event": "planned", "total": len(specs), "out": str(out),
           "plan": [{"index": s.index, "model": s.model, "shape": s.shape} for s in specs]})

    cfg = Config(models=models, out=out, backend=backend, validator=validator, count=count,
                 per_model=per_model, seeds=seeds, rng_seed=rng, dry_run=dry)
    final: dict[str, Any] = {}
    seen = 0
    for mode, chunk in build_graph(cfg).stream(
        {}, {"recursion_limit": len(specs) * 2 + 20}, stream_mode=["updates", "values"],
    ):
        if mode == "values":
            final = chunk
            continue
        update = chunk.get("process_case")
        if update:
            seen += 1
            write({"event": "case_done", "done": seen, "total": len(specs),
                   "funnel": update.get("funnel", {})})
    return {
        "out": str(out),
        "funnel": final.get("funnel", {}),
        "cases": _collect(out),
        "dropped": final.get("dropped", []),
        "manifest": json.loads((meta_dir(out) / "manifest.json").read_text(encoding="utf-8")),
    }


def route(state: StudioState) -> str:
    return "run" if state.get("models") else "list_models"


g = StateGraph(StudioState)
g.add_node("list_models", list_models)
g.add_node("run", run)
g.add_conditional_edges(START, route, {"run": "run", "list_models": "list_models"})
g.add_edge("list_models", END)
g.add_edge("run", END)
graph = g.compile()
