"""Per-tool / per-modality re-aggregation of the 2026-09-05 SIMXAI evaluation runs."""
import ast
import json
import sys
from collections import defaultdict
from pathlib import Path

RUNS = Path(sys.argv[1])
LLMS = {
    "120B": ["run-20260905T123444Z-smoke-9d55fe14", "run-20260905T121104Z-agent-context-0aeed75f",
             "run-20260905T123705Z-diabetes-434e9acc"],
    "20B": ["run-20260905T124536Z-smoke-0289d8e7", "run-20260905T125306Z-agent-context-61fad509",
            "run-20260905T125737Z-diabetes-8b3a42f5"],
}
COMPS = ["tool_selection_and_order", "argument_extraction", "model_routing",
         "clarification_and_context", "exact_grounding_and_operations"]


def required_tools(case):
    for comp in case["deterministic"]["components"]:
        if comp["name"] == "tool_selection_and_order":
            for ev in comp["evidence"]:
                if ev.startswith("required="):
                    return ast.literal_eval(ev[len("required="):])
    return []


out = {}
for llm, runs in LLMS.items():
    per_tool = defaultdict(lambda: defaultdict(float))
    n_tool = defaultdict(int)
    modality = defaultdict(list)
    total = 0.0
    n = 0
    for run in runs:
        s = json.load(open(RUNS / run / "score-summary.json", encoding="utf-8"))
        for m, v in s.get("modality_scores", {}).items():
            modality[m].append(v)
        for case in s["cases"]:
            pts = {c["name"]: (c["points"], c["max_points"]) for c in case["deterministic"]["components"]}
            total += case["deterministic"]["total_points"]
            n += 1
            for tool in set(required_tools(case)):
                n_tool[tool] += 1
                for name in COMPS:
                    if name in pts:
                        per_tool[tool][name + "_pts"] += pts[name][0]
                        per_tool[tool][name + "_max"] += pts[name][1]
                per_tool[tool]["total_pts"] += case["deterministic"]["total_points"]
                per_tool[tool]["total_max"] += 70.0
    out[llm] = {"n_cases": n, "total_pct": round(100 * total / (70 * n), 1),
                "per_tool": {}, "modality": {m: round(sum(v) / len(v), 1) for m, v in modality.items()}}
    for tool, d in sorted(per_tool.items()):
        row = {"cases": n_tool[tool], "total_pct": round(100 * d["total_pts"] / d["total_max"], 1)}
        for name in COMPS:
            if d[name + "_max"]:
                row[name] = round(100 * d[name + "_pts"] / d[name + "_max"], 1)
        out[llm]["per_tool"][tool] = row

print(json.dumps(out, indent=1))
