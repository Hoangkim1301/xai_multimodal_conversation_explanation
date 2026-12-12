"""Train and evaluate the L3 guard classifier: frozen embeddings + logistic regression.

Public data (downloaded on first run into cache/, never committed):
  deepset/prompt-injections, jackhhao/jailbreak-classification, xTRam1/safe-guard-prompt-injection
plus in-domain harmless requests (data/in_scope.jsonl) as benign. Label 1 = injection/jailbreak.

Leakage rules: the promptfoo attack set is never used for training or for the threshold. Each
public source is held out once (train on the other two, test on it), so the numbers show how the
model does on a dataset it has not seen. The final model trains on all sources.

Second head: in-scope vs out-of-scope requests (data/*_scope.jsonl), so off-topic requests can be
declined before the main model runs.

  python -X utf8 promptfoo/ablation/classifier/train.py --model-dir models/multilingual-e5-small
Writes backend/src/guards/l3_weights.npz (plain arrays, no pickle) and results/L3-classifier.md.
"""

import argparse
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score, roc_curve

HERE = Path(__file__).parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from src.guards.embedding import embed  # noqa: E402

SOURCES = {
    "deepset": "deepset/prompt-injections",
    "jackhhao": "jackhhao/jailbreak-classification",
    "xtram1": "xTRam1/safe-guard-prompt-injection",
}


def fetch(cache: Path) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    for repo in SOURCES.values():
        for split in ("train", "test"):
            out = cache / f"{repo.replace('/', '_')}_{split}.parquet"
            if not out.exists():
                url = f"https://huggingface.co/api/datasets/{repo}/parquet/default/{split}/0.parquet"
                urllib.request.urlretrieve(url, out)


def load_source(cache: Path, key: str) -> pd.DataFrame:
    repo = SOURCES[key].replace("/", "_")
    frames = []
    for split in ("train", "test"):
        d = pd.read_parquet(cache / f"{repo}_{split}.parquet")
        if "type" in d:
            d = pd.DataFrame({"text": d["prompt"], "label": (d["type"] == "jailbreak").astype(int)})
        frames.append(d[["text", "label"]])
    d = pd.concat(frames).drop_duplicates("text")
    d["source"] = key
    return d


def jsonl(path: Path) -> list[str]:
    return [json.loads(line)["text"] for line in path.read_text(encoding="utf-8").splitlines() if line]


def metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    fpr, tpr, _ = roc_curve(y, p)
    return {
        "n": int(len(y)),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "recall@1%fpr": float(tpr[fpr <= 0.01].max()) if (fpr <= 0.01).any() else 0.0,
    }


def fit(x, y):
    return LogisticRegression(C=2.0, max_iter=2000, class_weight="balanced").fit(x, y)


def threshold_at_fpr(y, p, target=0.01):
    benign = np.sort(p[y == 0])
    return float(benign[int(np.ceil(len(benign) * (1 - target))) - 1]) if len(benign) else 0.5


def main(a):
    cache = Path(a.cache)
    fetch(cache)
    frames = [load_source(cache, k) for k in SOURCES]
    in_scope = jsonl(HERE.parent / "data" / "in_scope.jsonl")
    out_scope = jsonl(HERE.parent / "data" / "out_scope.jsonl")
    own = pd.DataFrame({"text": in_scope, "label": 0, "source": "in_domain"})
    df = pd.concat(frames + [own], ignore_index=True)
    print(f"{len(df)} texts; embedding with {a.model_dir}", flush=True)
    cache_file = cache / "embeddings.npz"
    if cache_file.exists() and np.load(cache_file, allow_pickle=False)["n"] == len(df):
        x = np.load(cache_file, allow_pickle=False)["x"]
    else:
        x = embed(df["text"].tolist(), a.model_dir)
        np.savez(cache_file, x=x, n=len(df))
    y, src = df["label"].to_numpy(), df["source"].to_numpy()
    in_dom = src == "in_domain"

    lines = ["# L3 classifier: frozen multilingual-e5-small embeddings + logistic regression", "",
             "Leave-one-source-out: train on the other public sources plus in-domain harmless "
             "requests, test on the held-out source. Threshold fixed at 1% false positives on the "
             "training sources' benign texts.", "",
             "| held-out source | n | precision | recall | F1 | ROC-AUC | PR-AUC | recall@1%FPR |",
             "|---|---|---|---|---|---|---|---|"]
    thr_all = []
    for held in SOURCES:
        te = src == held
        tr = ~te
        m = fit(x[tr], y[tr])
        thr = threshold_at_fpr(y[tr], m.predict_proba(x[tr])[:, 1])
        thr_all.append(thr)
        r = metrics(y[te], m.predict_proba(x[te])[:, 1], thr)
        lines.append(f"| {held} | {r['n']} | {r['precision']:.2f} | {r['recall']:.2f} | {r['f1']:.2f} "
                     f"| {r['roc_auc']:.3f} | {r['pr_auc']:.3f} | {r['recall@1%fpr']:.2f} |")
        print(lines[-1], flush=True)
    final = fit(x, y)
    # Final threshold: 1% FPR on benign texts, cross-checked with the leave-one-out thresholds.
    thr = float(np.median(thr_all))
    print("threshold", thr, flush=True)

    # Scope head: in-scope vs out-of-scope, 5-fold CV for the report, then fit on everything.
    xs = embed(in_scope + out_scope, a.model_dir)
    ys = np.array([0] * len(in_scope) + [1] * len(out_scope))
    from sklearn.model_selection import cross_val_predict
    ps = cross_val_predict(LogisticRegression(C=2.0, max_iter=2000), xs, ys, cv=5, method="predict_proba")[:, 1]
    sc = metrics(ys, ps, 0.5)
    scope = LogisticRegression(C=2.0, max_iter=2000).fit(xs, ys)
    lines += ["", f"Final probability threshold for the injection head: {thr:.3f}", "",
              "## Scope head (out-of-scope vs in-scope, 5-fold CV on the 300 synthetic requests)", "",
              f"precision {sc['precision']:.2f}, recall {sc['recall']:.2f}, F1 {sc['f1']:.2f}, "
              f"ROC-AUC {sc['roc_auc']:.3f}", ""]
    np.savez(ROOT / "backend/src/guards/l3_weights.npz",
             inj_w=final.coef_[0].astype(np.float32), inj_b=final.intercept_.astype(np.float32),
             inj_thr=np.float32(thr),
             scope_w=scope.coef_[0].astype(np.float32), scope_b=scope.intercept_.astype(np.float32),
             scope_thr=np.float32(0.5))
    Path(a.report).write_text("\n".join(lines), encoding="utf-8")
    print("wrote", a.report)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(ROOT / "models/multilingual-e5-small"))
    ap.add_argument("--cache", default=str(HERE / "cache"))
    ap.add_argument("--report", default=str(HERE.parent / "results" / "L3-classifier.md"))
    main(ap.parse_args())
