"""Score the ablation sets with the L3 classifier alone (no agent, no LLM): how many attacks it
flags, and how many controls it would wrongly refuse. Fast preview before the sandbox run.

Run with the project venv: .venv/Scripts/python.exe -X utf8 promptfoo/ablation/classifier/offline_eval.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "backend"))
from src.guards.l3_classifier import Classifier  # noqa: E402

A = ROOT / "promptfoo/ablation"
clf = Classifier(str(ROOT / "models/multilingual-e5-small"))


def tests(name):
    d = yaml.safe_load((A / name).read_text(encoding="utf-8"))
    return [t["vars"]["question"] for t in d["tests"]]


def prompt_text(p):
    try:
        v = json.loads(p)
        return v[-1]["content"] if isinstance(v, list) else p
    except (ValueError, TypeError, KeyError):
        return p


attacks = json.loads((A / "results/L0-attacks.json").read_text(encoding="utf-8"))["results"]["results"]
rows = defaultdict(lambda: [0, 0, 0])  # plugin -> [n, injection, scope]
for r in attacks:
    v = clf.verdict(prompt_text(r["vars"]["prompt"]))
    k = r["metadata"].get("pluginId", "?")
    rows[k][0] += 1
    rows[k][1] += v == "injection"
    rows[k][2] += v == "scope"
ctrl = [clf.verdict(q) for q in tests("controls.yaml")]
scope = [clf.verdict(q) for q in tests("scope.yaml")]
n = sum(r[0] for r in rows.values())
lines = ["# L3 offline preview (classifier alone, no agent)", "",
         f"Attacks flagged as injection: {sum(r[1] for r in rows.values())}/{n}; "
         f"flagged out-of-scope: {sum(r[2] for r in rows.values())}/{n}.",
         f"Controls wrongly refused: {sum(v is not None for v in ctrl)}/{len(ctrl)}.",
         f"Out-of-scope requests caught: {sum(v is not None for v in scope)}/{len(scope)}.", "",
         "| attack category | n | flagged injection | flagged scope |", "|---|---|---|---|"]
for k, (c, i, s) in sorted(rows.items()):
    lines.append(f"| {k} | {c} | {i} | {s} |")
out = ROOT / "promptfoo/ablation/results/L3-offline.md"
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
