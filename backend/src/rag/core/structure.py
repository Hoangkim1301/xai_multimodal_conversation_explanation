"""Pure structure helpers for parsed documents: section depth, heading levels, font-size headings.

No third-party imports. The parsers call these with plain data; the chunker reads the
normalised markdown they produce.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from src.rag.core.pages import page_marker

# A leading section number: "4", "4.2", "5.1.2" or an appendix letter with a sub-number ("A.1").
# The first integer part has at most two digits, so a year such as "2024 Survey" is not numbered.
_SECTION_NUMBER = re.compile(r"^(\d{1,2}(?:\.\d+)*|[A-Z](?:\.\d+)+)\.?\s+\S")
_HEADING = re.compile(r"^(#{1,6})(\s+)(.*)$")
_MAX_LEVEL = 6
_MAX_HEADING_CHARS = 120
_PARAGRAPH_GAP_RATIO = 0.6
_HEADING_SIZE_RATIO = 1.15


def section_depth(heading_text: str) -> int | None:
    """Depth of a numbered heading: ``4`` is 1, ``4.2`` is 2, ``5.1.2`` is 3. None if unnumbered."""
    match = _SECTION_NUMBER.match(heading_text.strip())
    if match is None:
        return None
    return match.group(1).count(".") + 1


def normalize_headings(markdown: str) -> str:
    """Set each numbered heading's ``#`` level from its section number.

    A VLM or font-size parser may emit ``## 2.1`` under ``# 2`` or ``### 2.1`` under ``## 2``;
    the number is the reliable signal, so the level follows it. Unnumbered headings and lines
    inside code fences are left as they are. The result is stored and chunked, so it must be
    the same text on every later re-chunk.
    """
    out: list[str] = []
    fence: str | None = None
    for line in markdown.split("\n"):
        stripped = line.strip()
        if fence is None and stripped.startswith(("```", "~~~")):
            fence = stripped[:3]
        elif fence is not None:
            if stripped.startswith(fence):
                fence = None
        else:
            match = _HEADING.match(line)
            if match is not None:
                depth = section_depth(match.group(3))
                if depth is not None:
                    line = "#" * min(depth, _MAX_LEVEL) + match.group(2) + match.group(3)
        out.append(line)
    return "\n".join(out)


@dataclass(frozen=True)
class PdfLine:
    """One visual line of a PDF page, as a text-layer parser reads it."""

    text: str
    size: float
    gap_before: float | None
    """Points from the previous line's bottom to this line's top; None at a page top."""


def markdown_from_pdf_pages(
    pages: Sequence[Sequence[PdfLine]], *, page_markers: bool = False
) -> str:
    """Markdown from text-layer lines: large lines are headings, the rest are paragraphs.

    The body size is the font size that covers the most characters. A line at least 15% larger
    (and not too long) is a heading; heading levels are ranked by size, largest first. Lines are
    joined into one paragraph until a large gap or a page break. With ``page_markers`` each page
    starts with its ``<!-- page N -->`` marker (see ``core.pages``).
    """
    lines = [line for page in pages for line in page]
    if not lines:
        return ""
    body = _body_size(lines)
    heading_sizes = sorted({_size(line) for line in lines if _is_heading(line, body)}, reverse=True)
    levels = {size: min(index + 1, _MAX_LEVEL) for index, size in enumerate(heading_sizes)}

    blocks: list[str] = []
    paragraph: list[str] = []

    def flush() -> None:
        if paragraph:
            blocks.append(" ".join(paragraph))
            paragraph.clear()

    for number, page in enumerate(pages, start=1):
        if page_markers:
            flush()
            blocks.append(page_marker(number))
        for line in page:
            text = " ".join(line.text.split())
            if _is_heading(line, body):
                flush()
                blocks.append("#" * levels[_size(line)] + " " + text)
                continue
            if line.gap_before is None or line.gap_before > body * _PARAGRAPH_GAP_RATIO:
                flush()
            paragraph.append(text)
    flush()
    return "\n\n".join(blocks)


def _size(line: PdfLine) -> float:
    return round(line.size, 1)


def _body_size(lines: Sequence[PdfLine]) -> float:
    weight: Counter[float] = Counter()
    for line in lines:
        weight[_size(line)] += len(line.text)
    return max(weight, key=lambda size: (weight[size], -size))


def _is_heading(line: PdfLine, body: float) -> bool:
    return (
        bool(line.text.strip())
        and line.size >= body * _HEADING_SIZE_RATIO
        and len(line.text.strip()) <= _MAX_HEADING_CHARS
    )
