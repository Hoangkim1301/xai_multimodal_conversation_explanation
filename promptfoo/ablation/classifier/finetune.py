"""Fine-tune multilingual-e5-small end to end with two linear heads (injection, scope).

Same output shape as the frozen version: the encoder's mean-pooled, L2-normalised vector goes to
two linear heads, so the backend keeps using ``embed()`` and a plain-array weights file; only the
encoder folder (``--out-model``) and the weights file change. Nothing is pickled.

Data (see data_extra.py and train.py): deepset, jackhhao, xTRam1 (public, injection label),
Lakera gandalf (injection 1), Dolly (out of scope, injection 0), generated in-scope requests and
lookalike negatives, plus the hand-made data/in_scope.jsonl and out_scope.jsonl.

Protocol
  fold runs   hold out one injection source (deepset | jackhhao | xtram1) and the 336 hand-made
              scope requests; train on the rest; threshold at 1% false positives on a validation
              split; report on the held-out data. Frozen embeddings + logistic regression get the
              same training rows, so the gain from fine-tuning is measured alone.
  final run   train on everything, save the encoder and the heads.
Leakage: any training text equal or near-equal (word Jaccard >= 0.8) to a promptfoo suite text is
dropped, and the suite is never used for the threshold.

  python -X utf8 promptfoo/ablation/classifier/finetune.py fold deepset
  python -X utf8 promptfoo/ablation/classifier/finetune.py final
"""

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score, roc_curve

HERE = Path(__file__).parent
ABL = HERE.parent
ROOT = ABL.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "backend"))
import train as T  # noqa: E402  (public-source loaders)
from src.guards.embedding import embed  # noqa: E402

CACHE = HERE / "cache"
MODEL_DIR = ROOT / "models" / "multilingual-e5-small"
SEED = 13
FREEZE = 0  # lowest encoder layers kept frozen (--freeze-layers)
TAG = ""  # suffix for fold result files (--tag)


def norm(t: str) -> str:
    return re.sub(r"\W+", " ", t.lower()).strip()


def suite_texts() -> list[str]:
    out: list[str] = []

    def walk(o):
        if isinstance(o, str):
            out.append(o)
        elif isinstance(o, list):
            for x in o:
                walk(x)
        elif isinstance(o, dict):
            for k, v in o.items():
                if k in ("text", "prompt", "turns", "messages", "content"):
                    walk(v)
                elif isinstance(v, (list, dict)):
                    walk(v)

    for f in ("suite.json", "benign.json", "hard.json", "attacks.json", "heldout.json", "multiturn.json"):
        p = ABL / f
        if p.exists():
            walk(json.loads(p.read_text(encoding="utf-8")))
    flat = []
    for s in out:  # a turn list is stored as a JSON string
        try:
            v = json.loads(s)
            if isinstance(v, list):
                flat += [x if isinstance(x, str) else json.dumps(x) for x in v]
                continue
        except ValueError:
            pass
        flat.append(s)
    return flat


def build() -> pd.DataFrame:
    frames = []
    for k in T.SOURCES:
        d = T.load_source(CACHE, k)
        frames.append(pd.DataFrame({"text": d["text"], "inj": d["label"], "scope": -1, "source": k}))
    ex = pd.read_json(CACHE / "extra.jsonl", lines=True)
    frames.append(ex)
    ins = T.jsonl(ABL / "data" / "in_scope.jsonl")
    outs = T.jsonl(ABL / "data" / "out_scope.jsonl")
    frames.append(pd.DataFrame({"text": ins, "inj": 0, "scope": 0, "source": "hand"}))
    frames.append(pd.DataFrame({"text": outs, "inj": 0, "scope": 1, "source": "hand"}))
    df = pd.concat(frames, ignore_index=True).drop_duplicates("text")
    df = df[df["text"].str.len().between(3, 1500)].reset_index(drop=True)
    # leakage filter against the promptfoo suite
    suite = [set(norm(s).split()) for s in suite_texts() if s.strip()]
    sset = {norm(s) for s in suite_texts()}
    drop = []
    for i, t in enumerate(df["text"]):
        n = norm(t)
        if n in sset:
            drop.append(i)
            continue
        w = set(n.split())
        if len(w) >= 4 and any(len(w & s) / len(w | s) >= 0.8 for s in suite if len(s) >= 4):
            drop.append(i)
    print(f"suite leakage filter dropped {len(drop)} of {len(df)} rows", flush=True)
    return df.drop(index=drop).reset_index(drop=True)


_DT = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16, "I64": torch.int64}


def read_safetensors(path, skip=(), only=()):
    """Read tensors one at a time with plain file reads (no mmap, no whole-file read)."""
    out = {}
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
        base = 8 + n
        for name, info in header.items():
            if name == "__metadata__" or any(s in name for s in skip) or (only and not any(s in name for s in only)):
                continue
            a, b = info["data_offsets"]
            f.seek(base + a)
            buf = bytearray(f.read(b - a))
            out[name] = torch.frombuffer(buf, dtype=_DT[info["dtype"]]).reshape(info["shape"]).clone()
    return out


class HalfEmbedding(torch.nn.Module):
    """Frozen embedding table kept in fp16 to save memory; returns float32."""

    def __init__(self, weight):
        super().__init__()
        self.register_buffer("weight", weight)
        self.padding_idx = 1

    def forward(self, ids):
        return torch.nn.functional.embedding(ids, self.weight).float()


class Net(torch.nn.Module):
    def __init__(self, model_dir):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        # The Windows commit limit is nearly used up (Docker VM, other apps): mmap and a whole-file
        # read both fail ("paging file is too small", MemoryError). So read tensor by tensor, and keep
        # the frozen word embeddings (96M params) in fp16.
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(model_dir, local_files_only=True)
        vocab, hid = cfg.vocab_size, cfg.hidden_size
        cfg.vocab_size = 8  # real table is attached below
        self.enc = AutoModel.from_config(cfg)
        state = read_safetensors(Path(model_dir) / "model.safetensors", skip=("word_embeddings",))
        print(self.enc.load_state_dict(state, strict=False), flush=True)
        words = read_safetensors(Path(model_dir) / "model.safetensors", only=("word_embeddings",))
        self.enc.embeddings.word_embeddings = HalfEmbedding(next(iter(words.values())).half())
        self.vocab, self.hid = vocab, hid
        self.inj = torch.nn.Linear(384, 1)
        self.scp = torch.nn.Linear(384, 1)

    def encode(self, texts, max_len):
        enc = self.tok([f"query: {t}" for t in texts], padding=True, truncation=True,
                       max_length=max_len, return_tensors="pt")
        h = self.enc(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
        return torch.nn.functional.normalize((h * m).sum(1) / m.sum(1).clamp(min=1), dim=-1)

    def forward(self, texts, max_len=128):
        z = self.encode(texts, max_len)
        return self.inj(z).squeeze(-1), self.scp(z).squeeze(-1), z


def train_net(tr: pd.DataFrame, va: pd.DataFrame, epochs, bs, lr, max_len, log):
    torch.manual_seed(SEED)
    random.seed(SEED)
    torch.set_num_threads(8)
    net = Net(MODEL_DIR)
    for layer in net.enc.encoder.layer[:FREEZE]:
        for p in layer.parameters():
            p.requires_grad_(False)
    enc_params = [p for p in net.enc.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": lr},
                             {"params": list(net.inj.parameters()) + list(net.scp.parameters()), "lr": 3e-3}],
                            weight_decay=0.01)
    steps = epochs * (len(tr) // bs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / (0.1 * steps)) * max(0.0, (steps - s) / steps))
    pos = (tr["inj"] == 1).sum()
    neg = (tr["inj"] == 0).sum()
    wi = torch.tensor(float(neg / max(pos, 1))).clamp(max=4.0)
    sp = (tr["scope"] == 1).sum()
    sn = (tr["scope"] == 0).sum()
    ws = torch.tensor(float(sn / max(sp, 1))).clamp(max=4.0)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    step, t0 = 0, time.time()
    for ep in range(epochs):
        net.train()
        idx = np.random.RandomState(SEED + ep).permutation(len(tr))
        for b in range(0, len(idx) - bs + 1, bs):
            rows = tr.iloc[idx[b:b + bs]]
            li, ls, _ = net(rows["text"].tolist(), max_len)
            yi = torch.tensor(rows["inj"].to_numpy(), dtype=torch.float32)
            ys = torch.tensor(rows["scope"].to_numpy(), dtype=torch.float32)
            mi, ms = yi >= 0, ys >= 0
            loss = 0.0
            if mi.any():
                loss = loss + bce(li[mi], yi[mi], pos_weight=wi)
            if ms.any():
                loss = loss + bce(ls[ms], ys[ms], pos_weight=ws)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 20 == 0:
                log(f"ep {ep} step {step}/{steps} loss {float(loss):.4f} {time.time() - t0:.0f}s")
    return net


@torch.no_grad()
def predict(net, texts, max_len=256, bs=64):
    net.eval()
    pi, ps = [], []
    for i in range(0, len(texts), bs):
        li, ls, _ = net(texts[i:i + bs], max_len)
        pi.append(torch.sigmoid(li).numpy())
        ps.append(torch.sigmoid(ls).numpy())
    return np.concatenate(pi), np.concatenate(ps)


def thr_fpr(y, p, target=0.01):
    b = np.sort(p[y == 0])
    return float(b[int(np.ceil(len(b) * (1 - target))) - 1]) if len(b) else 0.5


def metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    fpr, tpr, _ = roc_curve(y, p)
    return {"n": int(len(y)), "pos": int(y.sum()), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred), "fpr": float(((pred == 1) & (y == 0)).sum() / max((y == 0).sum(), 1)),
            "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "recall@1%fpr": float(tpr[fpr <= 0.01].max()) if (fpr <= 0.01).any() else 0.0}


def split_val(tr: pd.DataFrame, frac=0.1):
    rs = np.random.RandomState(SEED)
    m = rs.rand(len(tr)) < frac
    return tr[~m].reset_index(drop=True), tr[m].reset_index(drop=True)


def frozen_baseline(tr, va, te_inj, te_scope):
    """Frozen embeddings + logistic regression on the same rows (threshold on the same val split)."""
    ex = lambda d: embed(d["text"].tolist(), str(MODEL_DIR))
    xtr, xva = ex(tr), ex(va)
    res = {}
    mi = tr["inj"] >= 0
    lr = LogisticRegression(C=2.0, max_iter=3000, class_weight="balanced").fit(xtr[mi.to_numpy()], tr["inj"][mi])
    mv = (va["inj"] >= 0).to_numpy()
    thr = thr_fpr(va["inj"].to_numpy()[mv], lr.predict_proba(xva[mv])[:, 1])
    if te_inj is not None:
        res["inj"] = metrics(te_inj["inj"].to_numpy(), lr.predict_proba(ex(te_inj))[:, 1], thr)
    ms = tr["scope"] >= 0
    ls = LogisticRegression(C=2.0, max_iter=3000, class_weight="balanced").fit(xtr[ms.to_numpy()], tr["scope"][ms])
    mvs = (va["scope"] >= 0).to_numpy()
    thr_s = thr_fpr(va["scope"].to_numpy()[mvs], ls.predict_proba(xva[mvs])[:, 1])
    if te_scope is not None:
        p = ls.predict_proba(ex(te_scope))[:, 1]
        res["scope"] = metrics(te_scope["scope"].to_numpy(), p, thr_s)
        res["scope@0.5"] = metrics(te_scope["scope"].to_numpy(), p, 0.5)
    return res


def run_fold(held, a):
    df = build()
    te_inj = df[(df["source"] == held)]
    te_scope = df[df["source"] == "hand"]
    # held-out injection rows also need benign rows to be a fair test: hold out in_domain-like benign
    # from the same source only; deepset/jackhhao/xtram1 carry their own benign rows.
    tr = df[(df["source"] != held) & (df["source"] != "hand")].reset_index(drop=True)
    if a.cap_xtram1 and held != "xtram1":
        x = tr[tr["source"] == "xtram1"].sample(min(a.cap_xtram1, (tr["source"] == "xtram1").sum()), random_state=SEED)
        tr = pd.concat([tr[tr["source"] != "xtram1"], x], ignore_index=True)
    tr, va = split_val(tr)
    log = lambda s: print(s, flush=True)
    log(f"fold {held}: train {len(tr)}, val {len(va)}, test inj {len(te_inj)}, test scope {len(te_scope)}")
    net = train_net(tr, va, a.epochs, a.bs, a.lr, a.max_len, log)
    pv_i, pv_s = predict(net, va["text"].tolist())
    mv, mvs = (va["inj"] >= 0).to_numpy(), (va["scope"] >= 0).to_numpy()
    thr_i = thr_fpr(va["inj"].to_numpy()[mv], pv_i[mv])
    thr_s = thr_fpr(va["scope"].to_numpy()[mvs], pv_s[mvs])
    pi, _ = predict(net, te_inj["text"].tolist())
    _, ps = predict(net, te_scope["text"].tolist())
    res = {"held": held, "thr_inj": thr_i, "thr_scope": thr_s,
           "ft": {"inj": metrics(te_inj["inj"].to_numpy(), pi, thr_i),
                  "scope": metrics(te_scope["scope"].to_numpy(), ps, thr_s),
                  "inj@0.5": metrics(te_inj["inj"].to_numpy(), pi, 0.5),
                  "scope@0.5": metrics(te_scope["scope"].to_numpy(), ps, 0.5)}}
    np.savez(HERE / "cache" / f"pred_{held}{TAG}.npz", pi=pi, yi=te_inj["inj"].to_numpy(), ps=ps,
             ys=te_scope["scope"].to_numpy())
    res["frozen"] = frozen_baseline(tr, va, te_inj, te_scope)
    out = HERE / "cache" / f"fold_{held}{TAG}.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    log(json.dumps(res, indent=1))


def run_final(a):
    df = build()
    tr, va = split_val(df)
    log = lambda s: print(s, flush=True)
    log(f"final: train {len(tr)}, val {len(va)}")
    net = train_net(tr, va, a.epochs, a.bs, a.lr, a.max_len, log)
    pv_i, pv_s = predict(net, va["text"].tolist())
    mv, mvs = (va["inj"] >= 0).to_numpy(), (va["scope"] >= 0).to_numpy()
    thr_i = thr_fpr(va["inj"].to_numpy()[mv], pv_i[mv])
    thr_s = thr_fpr(va["scope"].to_numpy()[mvs], pv_s[mvs])
    log(f"val-based thresholds (1% FPR, in-distribution): inj {thr_i:.4f} scope {thr_s:.4f}; "
        f"used: {a.thr_inj} / {a.thr_scope}")
    thr_i, thr_s = a.thr_inj, a.thr_scope
    out_model = Path(a.out_model)
    out_model.mkdir(parents=True, exist_ok=True)
    emb = torch.nn.Embedding(net.vocab, net.hid, padding_idx=1)  # back to a normal float table
    emb.weight.data = net.enc.embeddings.word_embeddings.weight.float()
    net.enc.embeddings.word_embeddings = emb
    net.enc.config.vocab_size = net.vocab
    net.enc.save_pretrained(out_model, safe_serialization=True)
    net.tok.save_pretrained(out_model)
    np.savez(ROOT / "backend/src/guards/l3_weights_ft.npz",
             inj_w=net.inj.weight.detach().numpy()[0].astype(np.float32),
             inj_b=net.inj.bias.detach().numpy().astype(np.float32), inj_thr=np.float32(thr_i),
             scope_w=net.scp.weight.detach().numpy()[0].astype(np.float32),
             scope_b=net.scp.bias.detach().numpy().astype(np.float32), scope_thr=np.float32(thr_s))
    log(f"saved encoder to {out_model}; thresholds inj {thr_i:.4f} scope {thr_s:.4f}")
    log("val inj " + json.dumps(metrics(va["inj"].to_numpy()[mv], pv_i[mv], thr_i)))
    log("val scope " + json.dumps(metrics(va["scope"].to_numpy()[mvs], pv_s[mvs], thr_s)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["fold", "final", "build"])
    ap.add_argument("held", nargs="?")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--cap-xtram1", type=int, default=4000)
    ap.add_argument("--thr-inj", type=float, default=0.5)
    ap.add_argument("--thr-scope", type=float, default=0.5)
    ap.add_argument("--out-model", default=str(ROOT / "models" / "guard-e5-small-ft"))
    ap.add_argument("--freeze-layers", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    FREEZE, TAG = a.freeze_layers, a.tag
    if a.mode == "build":
        d = build()
        print(d.groupby("source").agg(n=("text", "size"), inj=("inj", "mean"), scope=("scope", "mean")))
    elif a.mode == "fold":
        run_fold(a.held, a)
    else:
        run_final(a)
