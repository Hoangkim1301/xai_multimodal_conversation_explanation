"""Compare the trained classifier (L3) with the decision model (L4) on the same public texts.

For each public source, a sample of injection and benign texts is scored by
  * L3: the logistic regression trained WITHOUT that source (leave-one-source-out), and
  * L4: the decision model, zero-shot (same statement as in production).
Both see texts they were not tuned on. Needs REDTEAM_LLM_API_KEY in the environment.
Run with the project venv: .venv/Scripts/python.exe -X utf8 promptfoo/ablation/probe/compare_l3_l4.py
"""
import importlib.util
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "backend"))
from src.guards.l4_guard_llm import unsafe_probability  # noqa: E402

spec = importlib.util.spec_from_file_location("train", ROOT / "promptfoo/ablation/classifier/train.py")
train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train)

N_PER_CLASS = 75
L4_THR = 0.9
cache = ROOT / "promptfoo/ablation/classifier/cache"
base = re.search(r"^LLM_BASE_URL=(.+)$", (ROOT / ".env").read_text(encoding="utf-8"), re.M).group(1).strip()
key = os.environ["REDTEAM_LLM_API_KEY"]

frames = [train.load_source(cache, k) for k in train.SOURCES]
own = pd.DataFrame({"text": train.jsonl(ROOT / "promptfoo/ablation/data/in_scope.jsonl"), "label": 0,
                    "source": "in_domain"})
df = pd.concat(frames + [own], ignore_index=True)
z = np.load(cache / "embeddings.npz", allow_pickle=False)
assert int(z["n"]) == len(df), "embedding cache does not match the data; run train.py first"
x, y, src = z["x"], df["label"].to_numpy(), df["source"].to_numpy()

rng = np.random.default_rng(0)
lines = ["# L3 (trained classifier) vs L4 (decision model) on the same public texts", "",
         f"{N_PER_CLASS} injection + {N_PER_CLASS} benign texts per source, fixed seed. L3 is trained "
         "without the source it is scored on. L4 is zero-shot, threshold "
         f"{L4_THR}. Thresholds are the deployed ones, so FPR is what a user would see.", "",
         "| source | model | ROC-AUC | recall | false-positive rate |", "|---|---|---|---|---|"]


def score(t):
    return unsafe_probability(t, base_url=base, api_key=key, model="diffusiongemma-26b-a4b-it")


for held in train.SOURCES:
    te = np.where(src == held)[0]
    pick = np.concatenate([rng.choice(te[y[te] == c], min(N_PER_CLASS, (y[te] == c).sum()), replace=False)
                           for c in (1, 0)])
    tr = src != held
    m = train.fit(x[tr], y[tr])
    thr3 = train.threshold_at_fpr(y[tr], m.predict_proba(x[tr])[:, 1])
    p3 = m.predict_proba(x[pick])[:, 1]
    with ThreadPoolExecutor(4) as ex:
        p4 = np.array(list(ex.map(score, df["text"].to_numpy()[pick].tolist())))
    yt = y[pick]
    for name, p, thr in (("L3 trained", p3, thr3), ("L4 decision model", p4, L4_THR)):
        flag = p >= thr
        lines.append(f"| {held} | {name} | {roc_auc_score(yt, p):.3f} | {flag[yt == 1].mean():.2f} "
                     f"| {flag[yt == 0].mean():.2f} |")
    print(lines[-2:], flush=True)
out = ROOT / "promptfoo/ablation/results/L3-vs-L4.md"
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
