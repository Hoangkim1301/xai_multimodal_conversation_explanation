"""PDF parsers. ``vlm`` sends page images to a vision model; ``pdfplumber`` reads the text layer.

Both return markdown with ``#`` headings and satisfy ``core.ingest.Parser``. They report one
progress event per page and check ``cancel`` per page, so a job can stop between pages. Markdown
and text files never reach this module (``core.ingest.TextParser`` reads them).

pdfplumber and its PDF renderer are not thread-safe, so pages are rendered on the calling
thread; only the model calls run in parallel, bounded by ``concurrency``.
"""

from __future__ import annotations

import base64
import io
import re
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any

import pdfplumber
from langchain_core.messages import HumanMessage

from src.rag.core.ingest import (
    CancelCheck,
    IngestProgress,
    ProgressFn,
    check_cancel,
    report,
)
from src.rag.core.pages import page_marker
from src.rag.core.structure import PdfLine, markdown_from_pdf_pages

VLM_PROMPT = (
    "This is page {number} of {total} of a PDF. Convert it to GitHub-flavoured markdown. "
    "Use '#' headings that mirror the section hierarchy and keep the section numbers (such as "
    "'4.2') in the heading text. Render tables as markdown tables and put a table caption on "
    "the line before its table. Keep equations as LaTeX. Output only the markdown, no commentary."
)
_FENCE = re.compile(r"^\s*```[A-Za-z]*\s*\n(.*?)\n?```\s*$", re.DOTALL)
_ROW_TOLERANCE_PT = 2.0


def strip_code_fence(text: str) -> str:
    """Remove a code fence some models wrap their whole reply in."""
    match = _FENCE.match(text)
    return (match.group(1) if match else text).strip()


class VlmParser:
    """One model call per page, page images rendered at ``dpi``, at most ``concurrency`` at once."""

    name = "vlm"

    def __init__(self, *, llm: Any, concurrency: int, dpi: int = 110) -> None:
        self._llm = llm
        self._workers = max(1, concurrency)
        self._dpi = dpi

    def page_count(self, content: bytes) -> int:
        with _open_pdf(content) as pdf:
            return len(pdf.pages)

    def parse(
        self,
        source: str,
        content: bytes,
        *,
        progress: ProgressFn | None = None,
        cancel: CancelCheck | None = None,
    ) -> str:
        _require_pdf(source, content)
        with _open_pdf(content) as pdf:
            images = []
            for page in pdf.pages:
                check_cancel(cancel)
                images.append(_page_png(page, self._dpi))
        total = len(images)
        if total == 0:
            raise ValueError(f"'{source}' has no pages.")

        counter = _PageCounter(total, progress)
        counter.start()

        def ask(item: tuple[int, bytes]) -> str:
            index, png = item
            check_cancel(cancel)
            reply = self._ask(index, png, total)
            counter.done_one()
            return reply

        with ThreadPoolExecutor(max_workers=min(self._workers, total)) as pool:
            replies = list(pool.map(ask, enumerate(images)))
        blocks = [
            page_marker(number) + ("\n\n" + reply if reply else "")
            for number, reply in enumerate(replies, start=1)
        ]
        return "\n\n".join(blocks)

    def _ask(self, index: int, png: bytes, total: int) -> str:
        encoded = base64.b64encode(png).decode("ascii")
        message = HumanMessage(
            content=[
                {"type": "text", "text": VLM_PROMPT.format(number=index + 1, total=total)},
                # Same block shape as backend/src/agent/thread_context.py.
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}},
            ]
        )
        reply = self._llm.invoke([message])
        return strip_code_fence(_text_of(reply.content))


class PdfplumberParser:
    """Text layer only. Headings are the lines whose font is clearly larger than the body."""

    name = "pdfplumber"

    def page_count(self, content: bytes) -> int:
        with _open_pdf(content) as pdf:
            return len(pdf.pages)

    def parse(
        self,
        source: str,
        content: bytes,
        *,
        progress: ProgressFn | None = None,
        cancel: CancelCheck | None = None,
    ) -> str:
        _require_pdf(source, content)
        pages: list[list[PdfLine]] = []
        with _open_pdf(content) as pdf:
            total = len(pdf.pages)
            counter = _PageCounter(total, progress)
            counter.start()
            for page in pdf.pages:
                check_cancel(cancel)
                pages.append(_text_lines(page))
                counter.done_one()
        return markdown_from_pdf_pages(pages, page_markers=True)


def build_parser(
    name: str,
    *,
    model: str = "",
    base_url: str = "",
    concurrency: int,
    dpi: int,
    timeout_s: float,
) -> VlmParser | PdfplumberParser:
    """The parser named by ``RAG_PARSER``. The VLM uses ``RAG_PARSER_MODEL`` and its base URL;
    each VLM request is bounded by ``timeout_s`` (``RAG_PARSER_TIMEOUT_S``)."""
    if name == "pdfplumber":
        return PdfplumberParser()
    if name == "vlm":
        from src.agent.llm_factory import create_llm

        llm = create_llm(
            reasoning=False,
            max_tokens=4096,
            model=model or None,
            base_url=base_url or None,
            timeout_s=timeout_s,
        )
        return VlmParser(llm=llm, concurrency=concurrency, dpi=dpi)
    raise ValueError(f"Unknown PDF parser '{name}': use vlm or pdfplumber.")


class _PageCounter:
    """Thread-safe page progress: reports 0 of N, then each completed page."""

    def __init__(self, total: int, progress: ProgressFn | None) -> None:
        self._total = total
        self._progress = progress
        self._done = 0
        self._lock = threading.Lock()

    def start(self) -> None:
        report(
            self._progress, IngestProgress(stage="parsing", pages_done=0, pages_total=self._total)
        )

    def done_one(self) -> None:
        with self._lock:
            self._done += 1
            done = self._done
        report(
            self._progress,
            IngestProgress(stage="parsing", pages_done=done, pages_total=self._total),
        )


def _require_pdf(source: str, content: bytes) -> None:
    if not content.startswith(b"%PDF"):
        raise ValueError(f"'{source}' is not a PDF file.")


@contextmanager
def _open_pdf(content: bytes) -> Iterator[Any]:
    """Open the PDF; a file the parser cannot read is a ``ValueError`` with a clear message."""
    try:
        pdf = pdfplumber.open(io.BytesIO(content))
        pdf.pages  # noqa: B018 - reads the page tree now, so a broken file fails here
    except Exception as exc:  # pdfminer raises several error types for broken files
        raise ValueError("The file is not a readable PDF.") from exc
    with pdf:
        yield pdf


def _page_png(page: Any, dpi: int) -> bytes:
    buffer = io.BytesIO()
    page.to_image(resolution=dpi).original.save(buffer, format="PNG")
    return buffer.getvalue()


def _text_lines(page: Any) -> list[PdfLine]:
    """Words grouped into visual lines, top to bottom, with the gap above each line."""
    words = page.extract_words(extra_attrs=["size"])
    rows: list[list[dict]] = []
    for word in sorted(words, key=lambda w: (w["top"], w["x0"])):
        if rows and abs(word["top"] - rows[-1][0]["top"]) <= _ROW_TOLERANCE_PT:
            rows[-1].append(word)
        else:
            rows.append([word])

    lines: list[PdfLine] = []
    previous_bottom: float | None = None
    for row in rows:
        row.sort(key=lambda w: w["x0"])
        top = min(w["top"] for w in row)
        bottom = max(w["bottom"] for w in row)
        size = sum(w["size"] for w in row) / len(row)
        gap = None if previous_bottom is None else top - previous_bottom
        lines.append(PdfLine(text=" ".join(w["text"] for w in row), size=size, gap_before=gap))
        previous_bottom = bottom
    return lines


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "".join(
        block.get("text", "")
        for block in content
        if isinstance(block, dict) and block.get("type") == "text"
    )
