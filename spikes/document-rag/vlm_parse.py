"""Spike checks 4 and 5: pdfplumber page render, then page image -> markdown through create_llm().

Usage: python vlm_parse.py ENV_FILE PDF OUT_DIR PAGE [PAGE ...]   (pages are 1-based)
"""

import base64
import io
import os
import re
import sys
import time
from pathlib import Path

import pdfplumber
from langchain_core.messages import HumanMessage

REPO_BACKEND = Path(__file__).resolve().parents[2] / "backend"
sys.path.insert(0, str(REPO_BACKEND))

PROMPT = (
    "Convert this PDF page to GitHub-flavoured markdown. Use '#' headings that mirror the "
    "section hierarchy (keep section numbers such as '4.2' in the heading text). Render tables "
    "as markdown tables. Keep equations as LaTeX. Output only the markdown, no commentary."
)


def load_env(path: Path) -> None:
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")


def main(env: str, pdf: str, out_dir: str, pages: list[int]) -> None:
    load_env(Path(env))
    from src.agent.llm_factory import create_llm  # imported after env is loaded

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    llm = create_llm(reasoning=False, max_tokens=4096)
    print("client:", type(llm).__name__, "model:", llm.model_name)
    with pdfplumber.open(pdf) as doc:
        print("pages in pdf:", len(doc.pages))
        for n in pages:
            page = doc.pages[n - 1]
            t0 = time.perf_counter()
            img = page.to_image(resolution=110).original  # PIL image
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            t_render = time.perf_counter() - t0
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            print(f"page {n}: render {t_render:.2f}s size {img.size} png {len(buf.getvalue())/1024:.0f} KB")
            msg = HumanMessage(
                content=[
                    {"type": "text", "text": PROMPT},
                    # same block shape as backend/src/agent/thread_context.py
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ]
            )
            t0 = time.perf_counter()
            try:
                reply = llm.invoke([msg])
            except Exception as exc:  # noqa: BLE001 - spike: report any failure class
                print(f"page {n}: VLM ERROR {type(exc).__name__}: {str(exc)[:300]}")
                continue
            dt = time.perf_counter() - t0
            md = text_of(reply.content)
            (out / f"page{n}.md").write_text(md, encoding="utf-8")
            heads = re.findall(r"^#{1,6} .*$", md, flags=re.M)
            tables = len(re.findall(r"^\|[-: |]+\|$", md, flags=re.M))
            print(f"page {n}: VLM {dt:.1f}s chars {len(md)} headings {len(heads)} tables {tables}")
            for h in heads[:8]:
                print("   ", h[:100])
            print("    usage:", getattr(reply, "usage_metadata", None))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], [int(p) for p in sys.argv[4:]])
