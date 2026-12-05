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
    """First and last page the text of ``markdown[start:end]`` sits on.

    Whitespace and marker lines at the edges of the span are not text, so a span that runs into
    the next page's marker stays on its own page. ``None`` when the markdown has no markers.
    Text before the first marker counts as its page.
    """
    matches = list(PAGE_MARKER_RE.finditer(markdown))
    if not matches:
        return None
    markers = [(match.start(), int(match.group(1))) for match in matches]
    spans = [(match.start(), match.end()) for match in matches]
    first, last = _text_edges(markdown, spans, start, end)
    return _page_at(markers, first), _page_at(markers, last)


def _text_edges(
    markdown: str, marker_spans: list[tuple[int, int]], start: int, end: int
) -> tuple[int, int]:
    """Offsets of the first and last text character in ``[start, end)`` (or ``start`` if none)."""

    def marker_at(offset: int) -> tuple[int, int] | None:
        return next(((s, e) for s, e in marker_spans if s <= offset < e), None)

    first = start
    while first < end:
        skipped = marker_at(first)
        if skipped is not None:
            first = skipped[1]
        elif markdown[first].isspace():
            first += 1
        else:
            break
    last = end - 1
    while last >= first:
        skipped = marker_at(last)
        if skipped is not None:
            last = skipped[0] - 1
        elif markdown[last].isspace():
            last -= 1
        else:
            break
    return (first, last) if last >= first else (start, start)


def _page_at(markers: list[tuple[int, int]], offset: int) -> int:
    page = markers[0][1]
    for position, number in markers:
        if position > offset:
            break
        page = number
    return page
