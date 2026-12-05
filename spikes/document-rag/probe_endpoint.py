"""Spike check 3: list models and probe embedding / rerank routes. Never prints secrets."""

import os
import sys
from pathlib import Path

import httpx


def load_env(path: Path) -> None:
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def main(env_path: str) -> None:
    load_env(Path(env_path))
    base = os.environ["LLM_BASE_URL"].rstrip("/")
    headers = {"Authorization": f"Bearer {os.environ['LLM_API_KEY']}"}
    with httpx.Client(timeout=60, headers=headers) as c:
        r = c.get(f"{base}/models")
        print("GET /models ->", r.status_code)
        ids = []
        if r.status_code == 200:
            ids = [m["id"] for m in r.json().get("data", [])]
            print("models:", ids)
        else:
            print(r.text[:200])
        emb = [m for m in ids if any(s in m.lower() for s in ("emb", "bge", "e5"))]
        rer = [m for m in ids if "rank" in m.lower()]
        print("embedding-like:", emb, "rerank-like:", rer)
        for m in emb or ["<none-listed>"]:
            r = c.post(f"{base}/embeddings", json={"model": m, "input": ["hello world"]})
            dim = None
            if r.status_code == 200:
                dim = len(r.json()["data"][0]["embedding"])
            print("POST /embeddings", m, r.status_code, "dim", dim, "" if dim else r.text[:150])
        payload = {"query": "what is shap", "documents": ["SHAP explains models", "cats"]}
        for route in ("/rerank", "/v1/rerank"):
            for m in rer or ["<none-listed>"]:
                r = c.post(f"{base}{route}", json={"model": m, **payload})
                print("POST", route, m, r.status_code)
                if r.status_code == 200:
                    res = r.json()["results"]
                    print("  keys:", sorted(res[0]), "scores:", [(x["index"], x["relevance_score"]) for x in res])
                else:
                    print(" ", r.text[:120])


if __name__ == "__main__":
    main(sys.argv[1])
