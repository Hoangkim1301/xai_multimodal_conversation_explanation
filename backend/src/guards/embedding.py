"""Frozen text embedder for the guard classifier (L3): mean-pooled, L2-normalised.

Loads a local ``transformers`` model folder (``GUARD_EMBED_MODEL_DIR``); nothing is downloaded at
run time. ``intfloat/multilingual-e5-small`` expects the ``query: `` prefix, added here.
"""

from __future__ import annotations

import os
import threading

import numpy as np

_lock = threading.Lock()
_loaded: dict[str, tuple] = {}


def _load(model_dir: str):
    with _lock:
        if model_dir not in _loaded:
            import torch
            from transformers import AutoModel, AutoTokenizer

            torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
            tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
            model = AutoModel.from_pretrained(model_dir, local_files_only=True).eval()
            _loaded[model_dir] = (tok, model)
        return _loaded[model_dir]


def embed(texts: list[str], model_dir: str, *, batch: int = 32, max_len: int = 256) -> np.ndarray:
    """Embeddings of `texts`, shape (n, dim), unit length."""
    import torch

    tok, model = _load(model_dir)
    out: list[np.ndarray] = []
    for i in range(0, len(texts), batch):
        chunk = [f"query: {t}" for t in texts[i : i + batch]]
        enc = tok(chunk, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        with torch.no_grad():
            hidden = model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
        pooled = torch.nn.functional.normalize(pooled, dim=-1)
        out.append(pooled.numpy())
    return np.vstack(out) if out else np.zeros((0, 0), dtype=np.float32)
