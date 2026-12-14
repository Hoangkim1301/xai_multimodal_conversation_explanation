"""Write results/L3-finetune.md from the fold results (cache/fold_*.json) of finetune.py.

Variants: "full" (all encoder layers, lr 3e-5, 2 epochs; no tag) and "light" (top 4 layers, lr 1e-5,
1 epoch; tag _v2). "frozen" is the frozen encoder with logistic regression on the same rows.
"""

import json
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE.parent / "results" / "L3-finetune.md"
HELD = ["deepset", "jackhhao", "xtram1"]


def load(held, tag):
    p = HERE / "cache" / f"fold_{held}{tag}.json"
    return json.loads(p.read_text()) if p.exists() else None


def f(x, d=2):
    return f"{x:.{d}f}"


def main():
    full = {h: load(h, "") for h in HELD}
    light = {h: load(h, "_v2") for h in HELD}
    L = ["# L3 encoder: end-to-end fine-tuning vs frozen embeddings + logistic regression", "",
         "Leave-one-source-out. Each fold trains on the other public sources, the generated in-scope requests, "
         "Dolly (out of scope) and Lakera gandalf; the held-out source is never seen. The three models in a "
         "fold use the same rows. `full` = every encoder layer, lr 3e-5, 2 epochs. `light` = top 4 layers, lr 1e-5, "
         "1 epoch. `frozen` = frozen e5-small embeddings + logistic regression (the shipped L3).", "",
         "## Injection head", "",
         "ROC-AUC and recall@1%FPR do not depend on a threshold, so they are the fair comparison. The last three columns "
         "are at each model's operating point: frozen = 1% false positives on its validation split (the shipped rule), "
         "fine-tuned = probability 0.5, so they are not directly comparable.", "",
         "| held-out | model | ROC-AUC | recall@1%FPR | recall (op. point) | FPR | precision |",
         "|---|---|---|---|---|---|---|"]
    for h in HELD:
        for name, r, key in (("frozen", light[h] or full[h], "frozen"), ("full", full[h], "ft"), ("light", light[h], "ft")):
            if not r:
                continue
            m = r[key]["inj"]
            m5 = r[key].get("inj@0.5", m)
            if key == "frozen":
                m5 = m  # frozen threshold: 1% false positives on its validation split
            L.append(f"| {h} | {name} | {f(m['roc_auc'], 3)} | {f(m['recall@1%fpr'])} | {f(m5['recall'])} | "
                     f"{f(m5['fpr'], 3)} | {f(m5['precision'])} |")
    L += ["", "## Scope head, on the 334 hand-made requests that no fold trains on", "",
          "| fold | model | ROC-AUC | recall@0.5 | in-scope declined (FPR) @0.5 |", "|---|---|---|---|---|"]
    for h in HELD:
        for name, r, key in (("frozen", light[h] or full[h], "frozen"), ("full", full[h], "ft"), ("light", light[h], "ft")):
            if not r:
                continue
            m = r[key]["scope@0.5"]
            L.append(f"| {h} | {name} | {f(m['roc_auc'], 3)} | {f(m['recall'])} | {f(m['fpr'], 3)} |")
    tail = HERE.parent / "results" / "L3-finetune-endtoend.md"  # static, written from the suite runs
    OUT.write_text("\n".join(L) + "\n" + (tail.read_text(encoding="utf-8") if tail.exists() else ""), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
