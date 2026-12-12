"""Chunkers: ``fixed`` (character baseline) and ``structure`` (section-aware markdown chunks).

Heavy LangChain splitters are imported here, so the chunkers are plugin code, not core.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from src.rag.core.pages import strip_page_markers
from src.rag.core.types import Chunker, Span

logger = logging.getLogger(__name__)

_HEADERS = [
    ("#", "h1"),
    ("##", "h2"),
    ("###", "h3"),
    ("####", "h4"),
    ("#####", "h5"),
    ("######", "h6"),
]
_CAPTION = re.compile(r"^(table|figure|fig\.)\s*\d+", re.IGNORECASE)
_HEADING_LINE = re.compile(r"#{1,6}[ \t][^\n]*\s*")
_MIN_BUDGET = 50


class FixedChunker:
    """Recursive character splitting. Each span keeps its character offsets in the source."""

    name = "fixed"

    def __init__(self, *, chunk_size: int, chunk_overlap: int) -> None:
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            add_start_index=True,
        )

    def split(self, text: str) -> list[Span]:
        spans = []
        for document in self._splitter.create_documents([text]):
            start = int(document.metadata["start_index"])
            spans.append(
                Span(
                    text=document.page_content, start=start, end=start + len(document.page_content)
                )
            )
        return spans


class StructureChunker:
    """Chunks by heading. Each span carries its section path and exact offsets in the markdown.

    Sections come from ``MarkdownHeaderTextSplitter`` (the headings must already be normalised
    by ``core.structure.normalize_headings``). A section that fits is one span. An oversize
    section is packed paragraph by paragraph; a caption and an adjacent table are kept together
    when they fit; a paragraph still too long goes through ``RecursiveCharacterTextSplitter``.
    The path prefix counts against the size, so ``len(prefix + text) <= chunk_size`` unless the
    path alone is longer than half the size.
    """

    name = "structure"

    def __init__(self, *, chunk_size: int, chunk_overlap: int) -> None:
        self._size = chunk_size
        self._overlap = chunk_overlap
        self._headers = MarkdownHeaderTextSplitter(
            headers_to_split_on=_HEADERS, return_each_line=True, strip_headers=False
        )

    def split(self, text: str) -> list[Span]:
        if not text.strip():
            return []
        spans: list[Span] = []
        for start, end, path in _runs(text, self._headers.split_text(text)):
            body_start = _body_start(text, start, end)
            if body_start < end:
                spans.extend(self._split_section(text, body_start, end, path))
        return spans

    def _split_section(self, text: str, start: int, end: int, path: str) -> list[Span]:
        prefix = f"{path}\n\n" if path else ""
        budget = max(self._size - len(prefix), self._size // 2, _MIN_BUDGET)
        if end - start <= budget:
            return [Span(text=text[start:end], start=start, end=end, section=path)]

        spans: list[Span] = []
        packed: tuple[int, int] | None = None
        for unit_start, unit_end in _units(text, start, end, budget):
            if unit_end - unit_start > budget:
                if packed is not None:
                    spans.append(_span(text, *packed, path))
                    packed = None
                spans.extend(self._split_long(text, unit_start, unit_end, budget, path))
            elif packed is not None and unit_end - packed[0] <= budget:
                packed = (packed[0], unit_end)
            else:
                if packed is not None:
                    spans.append(_span(text, *packed, path))
                packed = (unit_start, unit_end)
        if packed is not None:
            spans.append(_span(text, *packed, path))
        return spans

    def _split_long(
        self, text: str, start: int, end: int, budget: int, path: str
    ) -> Iterator[Span]:
        overlap = min(self._overlap, budget // 4)
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=budget, chunk_overlap=overlap, add_start_index=True
        )
        piece_source = text[start:end]
        for document in splitter.create_documents([piece_source]):
            local = int(document.metadata["start_index"])
            piece_start = start + local
            yield Span(
                text=document.page_content,
                start=piece_start,
                end=piece_start + len(document.page_content),
                section=path,
            )


# Contextual retrieval (Anthropic, 2024): a short note that places each chunk in its document is
# embedded and BM25-indexed with the chunk. The prompt is Anthropic's published one.
CONTEXT_PROMPT = (
    "<document>\n{document}\n</document>\n"
    "Here is the chunk we want to situate within the whole document\n"
    "<chunk>\n{chunk}\n</chunk>\n"
    "Please give a short succinct context to situate this chunk within the overall document for "
    "the purposes of improving search retrieval of the chunk. Answer only with the succinct "
    "context and nothing else."
)
MAX_DOCUMENT_CHARS = 48_000
MAX_CONTEXT_CHARS = 600


class ContextualChunker:
    """``StructureChunker`` spans, each with an LLM-written note placing it in its document.

    One call per chunk, ``concurrency`` at a time. The call sees the whole document, or a window
    of ``MAX_DOCUMENT_CHARS`` around the chunk when the document is longer. A call that fails
    leaves that chunk without a note (it still indexes as a plain structure chunk) and logs a
    warning. The note goes into ``Span.context``; offsets and sections are the structure
    chunker's, so citations are unchanged.
    """

    name = "contextual"

    def __init__(self, *, base: Chunker, llm: Any, concurrency: int = 4) -> None:
        self.base = base
        self._llm = llm
        self._workers = max(1, concurrency)

    def split(self, text: str) -> list[Span]:
        spans = self.base.split(text)
        if not spans:
            return []
        with ThreadPoolExecutor(max_workers=min(self._workers, len(spans))) as pool:
            return list(pool.map(lambda span: self._with_context(text, span), spans))

    def _with_context(self, text: str, span: Span) -> Span:
        document = strip_page_markers(_window(text, span.start, span.end))
        prompt = CONTEXT_PROMPT.format(document=document, chunk=strip_page_markers(span.text))
        try:
            reply = self._llm.invoke(prompt)
        except Exception as error:
            logger.warning("contextual chunk note failed at offset %d: %s", span.start, error)
            return span
        note = " ".join(_content_text(reply.content).split())[:MAX_CONTEXT_CHARS]
        return replace(span, context=note)


def _window(text: str, start: int, end: int) -> str:
    """The document, or ``MAX_DOCUMENT_CHARS`` of it centred on ``[start, end)``."""
    if len(text) <= MAX_DOCUMENT_CHARS:
        return text
    centre = (start + end) // 2
    low = max(0, min(centre - MAX_DOCUMENT_CHARS // 2, len(text) - MAX_DOCUMENT_CHARS))
    return text[low : low + MAX_DOCUMENT_CHARS]


def _content_text(content: Any) -> str:
    """Reply text; content blocks other than text (reasoning) are dropped."""
    if isinstance(content, str):
        return content
    return "".join(
        block.get("text", "") if isinstance(block, dict) else str(block) for block in content
    )


def build_context_llm(*, model: str = "", base_url: str = "", timeout_s: float) -> Any:
    """The chat model that writes the notes: ``RAG_CONTEXT_MODEL`` at its base URL."""
    from src.agent.llm_factory import create_llm

    return create_llm(
        reasoning=False,
        max_tokens=256,
        model=model or None,
        base_url=base_url or None,
        timeout_s=timeout_s,
    )


def build_chunker(
    name: str,
    *,
    chunk_size: int,
    chunk_overlap: int,
    context_llm: Any = None,
    context_concurrency: int = 4,
) -> FixedChunker | StructureChunker | ContextualChunker:
    """The chunker named by ``RAG_CHUNKER`` (``fixed``, ``structure`` or ``contextual``).

    ``contextual`` needs ``context_llm`` (see ``build_context_llm``).
    """
    if name == "fixed":
        return FixedChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if name == "structure":
        return StructureChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if name == "contextual":
        if context_llm is None:
            raise ValueError("The contextual chunker needs a context_llm.")
        return ContextualChunker(
            base=StructureChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap),
            llm=context_llm,
            concurrency=context_concurrency,
        )
    raise ValueError(f"Unknown chunker '{name}': use fixed, structure or contextual.")


def _span(text: str, start: int, end: int, path: str) -> Span:
    return Span(text=text[start:end], start=start, end=end, section=path)


def _body_start(text: str, start: int, end: int) -> int:
    """Where the body of a section run starts: past its heading line, which the path names."""
    heading = _HEADING_LINE.match(text, start, end)
    return start if heading is None else heading.end()


def _runs(text: str, documents) -> Iterator[tuple[int, int, str]]:
    """Consecutive paragraph-documents with the same section path, as one (start, end, path)."""
    segments = [
        (start, end, _path_of(document.metadata))
        for document, (start, end) in zip(documents, _locate(text, documents), strict=True)
    ]
    current: tuple[int, int, str] | None = None
    for start, end, path in segments:
        if current is not None and current[2] == path:
            current = (current[0], end, path)
            continue
        if current is not None:
            yield current
        current = (start, end, path)
    if current is not None:
        yield current


def _path_of(metadata: dict[str, str]) -> str:
    names = [name for _, name in _HEADERS if name in metadata]
    return " > ".join(metadata[name] for name in names)


def _locate(text: str, documents) -> list[tuple[int, int]]:
    """Source offsets of each splitter document.

    The splitter strips each line and drops blank lines outside code fences, so each document's
    lines are matched in order against the source lines, skipping the blank ones between them.
    """
    lines = text.split("\n")
    offsets: list[tuple[int, int]] = []
    position = 0
    for line in lines:
        offsets.append((position, position + len(line)))
        position += len(line) + 1
    keys = ["".join(filter(str.isprintable, line.strip())) for line in lines]

    located: list[tuple[int, int]] = []
    cursor = 0
    for document in documents:
        first = last = None
        for content_line in document.page_content.split("\n"):
            while cursor < len(lines) and keys[cursor] != content_line:
                cursor += 1
            if cursor >= len(lines):
                raise ValueError("Could not locate a section in the markdown.")
            first = cursor if first is None else first
            last = cursor
            cursor += 1
        located.append((offsets[first][0], offsets[last][1]))
    return located


def _units(text: str, start: int, end: int, budget: int) -> Iterator[tuple[int, int]]:
    """Paragraphs of ``text[start:end]`` as source offsets; a caption joins its table if it fits."""
    paragraphs = list(_paragraphs(text, start, end))
    index = 0
    while index < len(paragraphs):
        current = paragraphs[index]
        nxt = paragraphs[index + 1] if index + 1 < len(paragraphs) else None
        if nxt is not None and _joins(text, current, nxt) and nxt[1] - current[0] <= budget:
            yield (current[0], nxt[1])
            index += 2
            continue
        yield current
        index += 1


def _joins(text: str, first: tuple[int, int], second: tuple[int, int]) -> bool:
    """A caption next to a table, in either order, belongs with that table."""
    first_is_caption = bool(_CAPTION.match(text[first[0] : first[1]].lstrip()))
    second_is_caption = bool(_CAPTION.match(text[second[0] : second[1]].lstrip()))
    first_is_table = text[first[0] : first[1]].lstrip().startswith("|")
    second_is_table = text[second[0] : second[1]].lstrip().startswith("|")
    return (first_is_caption and second_is_table) or (first_is_table and second_is_caption)


def _paragraphs(text: str, start: int, end: int) -> Iterator[tuple[int, int]]:
    """Blank-line separated blocks of ``text[start:end]`` as absolute (start, end) offsets."""
    block_start: int | None = None
    block_end = start
    position = start
    while position <= end:
        line_end = text.find("\n", position, end)
        line_end = end if line_end == -1 else line_end
        line = text[position:line_end]
        if line.strip():
            if block_start is None:
                block_start = position + (len(line) - len(line.lstrip()))
            block_end = position + len(line.rstrip())
        elif block_start is not None:
            yield (block_start, block_end)
            block_start = None
        if line_end >= end:
            break
        position = line_end + 1
    if block_start is not None:
        yield (block_start, block_end)
