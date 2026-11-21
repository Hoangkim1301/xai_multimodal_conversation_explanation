"""Numbers for the paper from the frozen 3x run (replaces aggregate_judges.py for the final data).

Reads langfuse_eval/snapshots/final-records.json (written by the final report script: per pass and
case: code, judge, strict, jv) and the scenario YAML (required tools, suite). Writes
final-numbers.json and per-tool-judges.json next to this file. Run from anywhere:
    python docs/paper/final_numbers.py
"""
import json, math, pathlib, glob
from collections import Counter, defaultdict
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
rec = json.loads((ROOT / "langfuse_eval/snapshots/final-records.json").read_text(encoding="utf-8"))
EXCLUDED = ["complex-ambiguous-model-015", "complex-thread-isolation-017",
            "context-clarification-recovery-031", "text-llm-opinion-imdb-057",
            "text-how-to-still-ag-news-060"]
J = ["answer_relevance", "groundedness", "no_causal_overclaim",
     "no_fabrication_after_failure", "no_unrequested_verdict"]

scen = {}
for f in glob.glob(str(ROOT / "langfuse_eval/scenarios/*.yaml")):
    y = yaml.safe_load(open(f, encoding="utf-8"))
    scen[y["id"]] = y
suite = {i: y["metadata"]["suite"] for i, y in scen.items()}


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n; m = (p + z * z / 2 / n) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return (m - h, m + h)


def stat(k, n):
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "pct": round(100 * k / n, 1), "lo": round(100 * lo, 1), "hi": round(100 * hi, 1)}


passes = sorted(rec)
out = {"passes": passes}
for label, drop in (("all", set()), ("adjusted", set(EXCLUDED))):
    d = {}
    ids = [i for i in rec[passes[0]] if i not in drop]
    d["cases"] = len(ids)
    for m in ("code", "judge", "strict"):
        d["per_pass_" + m] = {p: stat(sum(rec[p][i][m] for i in ids), len(ids)) for p in passes}
        d["pooled_" + m] = stat(sum(rec[p][i][m] for p in passes for i in ids), len(ids) * len(passes))
        d["passk_" + m] = stat(sum(all(rec[p][i][m] for p in passes) for i in ids), len(ids))
        d["anyk_" + m] = stat(sum(any(rec[p][i][m] for p in passes) for i in ids), len(ids))
    d["suite"] = {}
    for s in sorted(set(suite.values())):
        sid = [i for i in ids if suite.get(i) == s]
        if sid:
            d["suite"][s] = {m: stat(sum(rec[p][i][m] for p in passes for i in sid), len(sid) * len(passes))
                             for m in ("code", "judge", "strict")}
            d["suite"][s]["cases"] = len(sid)
    d["judges"] = {}
    for j in J:
        v = [rec[p][i]["jv"][j] for p in passes for i in ids]
        d["judges"][j] = {"true": sum(x is True for x in v), "false": sum(x is False for x in v),
                          "unknown": sum(x is None for x in v), "n": len(v)}
    out[label] = d

# per tool (scenario-runs pooled over the 3 passes; all 90 cases)
pt = defaultdict(lambda: {"n": 0, "pass": 0, "strict": 0, "g": Counter(), "o": Counter(), "v": Counter()})
for i, y in scen.items():
    if i not in rec[passes[0]]:
        continue
    tools = {t["name"] for t in y["expected_output"].get("required_tools", [])}
    for t in tools:
        for p in passes:
            r = rec[p][i]; row = pt[t]
            row["n"] += 1; row["pass"] += r["code"]; row["strict"] += r["strict"]
            row["g"][r["jv"]["groundedness"]] += 1
            row["o"][r["jv"]["no_causal_overclaim"]] += 1
            row["v"][r["jv"]["no_unrequested_verdict"]] += 1
tools_out = []
for t, r in sorted(pt.items(), key=lambda kv: (-kv[1]["n"], kv[0])):
    tools_out.append({"tool": t, "n": r["n"], "pass": r["pass"], "strict": r["strict"],
                      "grounded_true": r["g"][True], "grounded_false": r["g"][False], "grounded_unknown": r["g"][None],
                      "overclaim_flagged": r["o"][False], "overclaim_unknown": r["o"][None],
                      "verdict_flagged": r["v"][False]})
out["per_tool"] = tools_out
no_tool = [i for i, y in scen.items() if i in rec[passes[0]] and not y["expected_output"].get("required_tools")]
out["no_tool_cases"] = len(no_tool)
# cases where code passes but some judge fails (the "disagree" count), pooled runs
dis = sum(1 for p in passes for i in rec[p] if rec[p][i]["code"] and not rec[p][i]["judge"])
out["code_pass_judge_fail_runs"] = dis
out["code_pass_runs"] = sum(rec[p][i]["code"] for p in passes for i in rec[p])
(pathlib.Path(__file__).with_name("final-numbers.json")).write_text(json.dumps(out, indent=1), encoding="utf-8")
(pathlib.Path(__file__).with_name("per-tool-judges.json")).write_text(json.dumps(tools_out, indent=1), encoding="utf-8")
print(json.dumps({k: out[k] for k in ("all", "adjusted")}, indent=1)[:6000])
for r in tools_out: print(r)
print(out["no_tool_cases"], dis, out["code_pass_runs"])
