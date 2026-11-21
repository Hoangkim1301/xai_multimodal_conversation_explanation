"""Cohen's kappa between two reviewers' exported JSON files.

Usage: python -I langfuse_eval/review/kappa.py review-A.json review-B.json
"""

import json
import sys


def load(path: str) -> dict[str, str]:
    with open(path, encoding="utf8") as fh:
        return {r["id"]: r["verdict"] for r in json.load(fh)["results"]}


def kappa(a: dict[str, str], b: dict[str, str]) -> None:
    ids = [i for i in a if a[i] in ("ok", "bad") and b.get(i) in ("ok", "bad")]
    n = len(ids)
    if not n:
        raise SystemExit("no case rated by both reviewers")
    both_bad = sum(a[i] == "bad" and b[i] == "bad" for i in ids)
    both_ok = sum(a[i] == "ok" and b[i] == "ok" for i in ids)
    po = (both_bad + both_ok) / n
    pa_bad = sum(a[i] == "bad" for i in ids) / n
    pb_bad = sum(b[i] == "bad" for i in ids) / n
    pe = pa_bad * pb_bad + (1 - pa_bad) * (1 - pb_bad)
    k = 1.0 if pe == 1 else (po - pe) / (1 - pe)
    print(f"cases rated by both: {n}")
    print(f"agreement: {po:.1%}  (both problem: {both_bad}, both ok: {both_ok})")
    print(f"reviewer A flagged {pa_bad * n:.0f}, reviewer B flagged {pb_bad * n:.0f}")
    print(f"Cohen's kappa: {k:.3f}")
    print("disagreements:", ", ".join(i for i in ids if a[i] != b[i]) or "none")


if __name__ == "__main__":
    kappa(load(sys.argv[1]), load(sys.argv[2]))
