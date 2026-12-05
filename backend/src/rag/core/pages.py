"""Page markers in the stored markdown: which PDF page a stored offset sits on.

Parsers write ``<!-- page N -->`` on its own line before each page's markdown. The markers stay
in the stored markdown, so a chunk's ``start``/``end`` offsets index it with the markers in place.
The chunk text drops them (``strip_page_markers``) before it is embedded and cited. Markdown
without markers (a plain ``.md`` upload) has no pages.
"""

from __future__ import annotations

import re

PAGE_MARKER_RE = re.compile(r"^<!-- page (\d+) -->$", re.MULTILINE)
_BLANK_RUN = re.compile(r"\n{3,}")


def page_marker(number: int) -> str:
    return f"<!-- page {number} -->"


def strip_page_markers(text: str) -> str:
    """``text`` without its page marker lines; text with no marker is returned unchanged."""
    if not PAGE_MARKER_RE.search(text):
        return text
    return _BLANK_RUN.sub("\n\n", PAGE_MARKER_RE.sub("", text)).strip()


def page_range(markdown: str, start: int, end: int) -> tuple[int, int] | None:
    """First and last page the characters ``[start, end)`` of ``markdown`` touch.

    ``None`` when the markdown has no markers. Text before the first marker counts as its page.
    """
    markers = [(match.start(), int(match.group(1))) for match in PAGE_MARKER_RE.finditer(markdown)]
    if not markers:
        return None
    return _page_at(markers, start), _page_at(markers, max(start, end - 1))


def _page_at(markers: list[tuple[int, int]], offset: int) -> int:
    page = markers[0][1]
    for position, number in markers:
        if position > offset:
            break
        page = number
    return page
