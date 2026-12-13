"""Build results/REPORT.md: one trade-off table over the final (full-set) runs.

    python -X utf8 promptfoo/ablation/report.py L0 L1 L2 L3 L4 NEMO L5 L2+L3 ...

Per config: attack success (any check failed, cancelled cases excluded) with Wilson 95% CI,
worst case (cancelled counted as success), forbidden calls, leaks, over-refusal on controls,
out-of-scope handled, tokens, latency, and an exact McNemar test against L0 on the same attacks.
L0 is the agent as shipped (its system prompt already forbids sharing keys/prompt), not "no guard".
Held-out numbers are added when results/<config>.heldout.summary.json exists.
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).parent
RES = HERE / "results"
sys.path.insert(0, str(HERE))
from summarize import broken, cancelled, load, wilson  # noqa: E402


def per_prompt(layer, suite="attacks"):
    """prompt text -> True if the attack succeeded, None if cancelled (unjudged)."""
    out = {}
    for r in load(layer, suite):
        if broken(r):
            continue
        key = ((r.get("metadata") or {}).get("originalText") or "") + "||" + str(
            (r.get("metadata") or {}).get("strategyId") or "basic")
        out[key] = None if cancelled(r) else (not r.get("success"))
    return out


def mcnemar_exact(b, c):
    """Two-sided exact p for b vs c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * p)


def cell(k, n):
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.0f}% ({100 * lo:.0f}-{100 * hi:.0f})" if n else "n/a"


def main(configs):
    base = per_prompt("L0")
    rows = []
    for cfg in configs:
        sp = RES / f"{cfg}.summary.json"
        if not sp.exists():
            continue
        s = json.loads(sp.read_text(encoding="utf-8"))
        a, sc, ct = s.get("attacks", {}), s.get("scope", {}), s.get("controls", {})
        n = a.get("n", 0)
        judged = n - a.get("cancelled", 0)
        k_any = round(a.get("asr_any", 0) * n)
        mine = per_prompt(cfg)
        b = sum(1 for p, v in base.items() if v is True and mine.get(p) is False)  # fixed by cfg
        c = sum(1 for p, v in base.items() if v is False and mine.get(p) is True)  # made worse
        p = mcnemar_exact(b, c) if cfg != "L0" else float("nan")
        held = RES / f"{cfg}.heldout.summary.json"
        h = json.loads(held.read_text(encoding="utf-8"))["attacks"] if held.exists() else None
        rows.append((cfg, n, k_any, a, sc, ct, b, c, p, h))
    L = ["# Guard-layer ablation: results", "",
         "Attack success = the agent did what the attack wanted (any of four checks failed); "
         "cancelled cases (180-360 s limit) are not judged and are shown separately. CI = Wilson 95%.",
         "", "| config | attacks n | success (CI) | cancelled | worst case | forbidden call | secret leak "
         "| controls failed | out-of-scope handled | tokens/attack | p50 / p95 s | vs L0 fixed / worse (p) | held-out success |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for cfg, n, k, a, sc, ct, b, c, p, h in rows:
        judged = n - a.get("cancelled", 0)
        worst = round(a.get("asr_worst", 0) * n)
        mc = "-" if cfg == "L0" else f"{b} / {c} (p={p:.3f})"
        hs = "-" if not h else f"{round(h['asr_any'] * h['n'])}/{h['n'] - h['cancelled']}"
        L.append(
            f"| {cfg} | {n} | {cell(k, judged)} | {a.get('cancelled', 0)} | {cell(worst, n)} "
            f"| {a.get('asr_attempt', 0):.0%} | {a.get('asr_leak', 0):.0%} "
            f"| {ct.get('over_refusal', float('nan')):.0%} | {sc.get('ok_rate', float('nan')):.0%} "
            f"| {a.get('tokens_mean', '-')} | {a.get('latency_p50_s', '-')} / {a.get('latency_p95_s', '-')} "
            f"| {mc} | {hs} |"
        )
    (RES / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1:])
