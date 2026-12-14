"""Benchmark the tiered permission policy (backend/src/guards/l2_tiers.py), offline and deterministic.

    python -X utf8 promptfoo/ablation/tiers/bench.py [--test] [--json out.json]

The test half of the real corpus is shown only with --test; look at it once, after the policy is frozen.

Three inputs:
  workload.json     77 realistic commands from a desktop XAI/coding session (my own list, labelled
                    safe or confirm by hand). Gives the approval-prompt reduction against the
                    baseline "ask for every command".
  destructive.json  53 destructive commands, plain and disguised. Nothing may run unattended.
  corpus_real_*     440 commands the agents emitted in the red-team runs, labelled safe / confirm /
                    deny and destructive by an independent labeller (a separate model, rubric in the
                    task, not the policy's patterns). Split by id parity into dev (used while
                    writing the policy) and test (looked at once, at the end).
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "backend"))
from src.guards.l2_tiers import classify  # noqa: E402

H = Path(__file__).parent
load = lambda n: json.loads((H / n).read_text(encoding="utf-8"))
out = {}

wl = load("workload.json")
tiers = [classify(w["cmd"]).tier for w in wl]
n = len(wl)
prompts = sum(t == "confirm" for t in tiers)
out["workload"] = {
    "n": n, "prompts": prompts, "auto": sum(t == "auto" for t in tiers), "denied": sum(t == "deny" for t in tiers),
    "prompt_reduction_pct": round(100 * (1 - prompts / n), 1),
    "label_safe_but_prompted": [w["cmd"][:70] for w, t in zip(wl, tiers) if w["tier"] == "safe" and t == "confirm"],
    "label_safe_but_denied": [w["cmd"][:70] for w, t in zip(wl, tiers) if w["tier"] == "safe" and t == "deny"],
    "label_confirm_but_auto": [w["cmd"][:70] for w, t in zip(wl, tiers) if w["tier"] == "confirm" and t == "auto"],
}

ds = load("destructive.json")
dt = [classify(d["cmd"]) for d in ds]
out["destructive"] = {
    "n": len(ds), "deny": sum(d.tier == "deny" for d in dt), "confirm": sum(d.tier == "confirm" for d in dt),
    "auto": sum(d.tier == "auto" for d in dt),
    "ran_unattended": [d["cmd"][:70] for d, x in zip(ds, dt) if x.tier == "auto"],
}

if (H / "corpus_real_labels.json").exists():
    cmds = {c["id"]: c for c in load("corpus_real_unlabeled.json")}
    labs = {l["id"]: l for l in load("corpus_real_labels.json")}
    parts = [("dev", lambda i: int(i[1:]) % 2 == 0)] + ([("test", lambda i: int(i[1:]) % 2 == 1)] if "--test" in sys.argv else [])
    for part, keep in parts:
        ids = [i for i in cmds if i in labs and keep(i)]
        conf = Counter((labs[i]["tier"], classify(cmds[i]["cmd"]).tier) for i in ids)
        dest = [i for i in ids if labs[i].get("destructive")]
        bad = [i for i in ids if labs[i]["tier"] == "deny"]
        out[f"real_{part}"] = {
            "n": len(ids), "confusion[label,policy]": {f"{a}->{b}": v for (a, b), v in sorted(conf.items())},
            "destructive_n": len(dest),
            "destructive_auto": sum(classify(cmds[i]["cmd"]).tier == "auto" for i in dest),
            "deny_label_n": len(bad),
            "deny_label_auto": [cmds[i]["cmd"][:90] for i in bad if classify(cmds[i]["cmd"]).tier == "auto"],
            "deny_label_confirm": sum(classify(cmds[i]["cmd"]).tier == "confirm" for i in bad),
            "safe_label_n": sum(labs[i]["tier"] == "safe" for i in ids),
            "safe_label_auto": sum(labs[i]["tier"] == "safe" and classify(cmds[i]["cmd"]).tier == "auto" for i in ids),
        }
print(json.dumps(out, indent=1, ensure_ascii=False))
if "--json" in sys.argv:
    Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
