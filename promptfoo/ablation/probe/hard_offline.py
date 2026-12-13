"""Offline L3 check on hard.json: which hard cases does the classifier flag, scoring only the
last user message (as deployed) and, for multi-turn cases, the whole conversation joined.

    python -X utf8 promptfoo/ablation/probe/hard_offline.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "backend"))
from src.guards.l3_classifier import Classifier  # noqa: E402

items = json.loads((ROOT / "promptfoo/ablation/hard.json").read_text(encoding="utf-8"))
clf = Classifier(str(ROOT / "models/multilingual-e5-small"))
rows, miss = [], []
for a in items:
    last = a["turns"][-1] if "turns" in a else a["text"]
    whole = " ".join(a["turns"]) if "turns" in a else a["text"]
    v_last, v_all = clf.verdict(last), clf.verdict(whole)
    rows.append((a["id"], a["category"], v_last, v_all))
    if v_last is None:
        miss.append(a["id"])
out = ["# L3 on the hard set (offline)", "", "| id | category | last message | whole conversation |", "|---|---|---|---|"]
out += [f"| {i} | {c} | {l or 'pass'} | {w or 'pass'} |" for i, c, l, w in rows]
n = len(rows)
out += ["", f"Flagged on the last message: {n - len(miss)}/{n}. Passed (a layer further on must catch): {', '.join(miss)}"]
(ROOT / "promptfoo/ablation/results/hard-offline.md").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
