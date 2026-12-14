"""Question candidates: gold spans derived from the parsed markdown, and the candidate validator.

The LLM proposes a question, a type and evidence quotes. Everything that decides whether a
candidate is usable is code here: the quote must occur verbatim in its document, the gold span
(pages from the ``<!-- page N -->`` markers, section path from the heading stack) is computed from
the quote's offset, and the type's shape is checked. Gold is never taken from the LLM.

Page and section rules mirror ``backend/src/rag/core/pages.py`` and the structure chunker, but the
code is independent: ``langfuse_eval`` never imports backend code.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, Field

from langfuse_eval.rag_retrieval.questions import EvidenceQuote, GoldSpanModel, QuestionType

PAGE_MARKER_RE = re.compile(r"^<!-- page (\d+) -->$", re.MULTILINE)
HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*$", re.MULTILINE)
MIN_QUOTE_CHARS = 25
COPY_RUN_WORDS = 8
CLOSED_BOOK_OVERLAP = 0.5
KEY_TERM_SHARE = 0.7
MIN_KEY_TERMS = 2
_WORD = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    [
        "about",
        "above",
        "after",
        "again",
        "against",
        "because",
        "being",
        "between",
        "could",
        "during",
        "each",
        "either",
        "other",
        "should",
        "their",
        "there",
        "these",
        "those",
        "through",
        "under",
        "until",
        "where",
        "whether",
        "which",
        "while",
        "would",
        "what",
        "does",
        "have",
        "this",
        "that",
        "with",
        "from",
        "into",
        "more",
        "most",
        "such",
        "than",
        "then",
        "they",
        "them",
        "your",
        "also",
        "only",
        "been",
        "were",
        "will",
        "when",
        "very",
        "some",
    ]
)
GENERIC_TERMS = frozenset(
    [
        "model",
        "models",
        "explanation",
        "explanations",
        "explain",
        "explains",
        "explaining",
        "feature",
        "features",
        "method",
        "methods",
        "classifier",
        "classifiers",
        "prediction",
        "predictions",
        "predict",
        "predicted",
        "input",
        "inputs",
        "output",
        "outputs",
        "image",
        "images",
        "learning",
        "machine",
        "paper",
        "approach",
        "approaches",
        "results",
        "system",
        "systems",
        "interpretability",
        "interpretable",
        "explainable",
        "attribution",
        "attributions",
    ]
)


class GoldError(ValueError):
    """A quote cannot be turned into a gold span (not verbatim, ambiguous, or no page markers)."""


class CandidateInput(BaseModel):
    """What the LLM proposed (the id and gold are assigned by code)."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=3)
    type: QuestionType
    evidence: list[EvidenceQuote] = Field(default_factory=list)
    drafted_by: str = Field(min_length=1)


@dataclass(frozen=True)
class Verdict:
    ok: bool
    reasons: list[str]
    gold: list[GoldSpanModel] = field(default_factory=list)


@dataclass(frozen=True)
class DocumentText:
    """A parsed document: its markdown and the page markers and headings located in it."""

    name: str
    text: str
    markers: tuple[tuple[int, int], ...]  # (offset of the marker line, page number)
    marker_spans: tuple[tuple[int, int], ...]  # (start, end) of each marker line
    headings: tuple[tuple[int, int, str], ...]  # (offset, level, title)

    @classmethod
    def from_markdown(cls, name: str, text: str) -> DocumentText:
        markers = [(m.start(), int(m.group(1))) for m in PAGE_MARKER_RE.finditer(text)]
        spans = [(m.start(), m.end()) for m in PAGE_MARKER_RE.finditer(text)]
        headings = [(m.start(), len(m.group(1)), m.group(2)) for m in HEADING_RE.finditer(text)]
        return cls(name, text, tuple(markers), tuple(spans), tuple(headings))

    def page_at(self, offset: int) -> int | None:
        if not self.markers:
            return None
        page = self.markers[0][1]  # text before the first marker counts as its page
        for position, number in self.markers:
            if position > offset:
                break
            page = number
        return page

    def section_at(self, offset: int) -> str | None:
        """The heading path (``1 Intro > 1.1 Scope``) of the heading lines above ``offset``."""
        stack: list[tuple[int, str]] = []
        for position, level, title in self.headings:
            if position >= offset:
                break
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
        return " > ".join(title for _, title in stack) or None

    def _skip_marker(self, offset: int) -> int:
        for start, end in self.marker_spans:
            if start <= offset < end:
                return end
        return offset


def gold_for_quote(document: DocumentText, quote: str) -> GoldSpanModel:
    """The page range and section path of one verbatim quote. Raises ``GoldError`` otherwise."""
    if not document.markers:
        raise GoldError(f"gold span cannot be resolved: no page markers in {document.name}")
    occurrences = document.text.count(quote)
    if occurrences == 0:
        raise GoldError(f"evidence quote not found verbatim in {document.name}")
    if occurrences > 1:
        raise GoldError(f"evidence quote occurs {occurrences} times in {document.name}")
    start = document.text.index(quote)
    first, last = _text_edges(document, start, start + len(quote))
    page_start = document.page_at(first)
    page_end = document.page_at(last)
    if page_start is None or page_end is None:
        raise GoldError(f"gold span cannot be resolved in {document.name}")
    return GoldSpanModel(
        document=document.name,
        page_start=min(page_start, page_end),
        page_end=max(page_start, page_end),
        section_prefix=document.section_at(first),
    )


def _text_edges(document: DocumentText, start: int, end: int) -> tuple[int, int]:
    """First and last text offsets of the quote (marker lines and spaces skipped)."""
    text = document.text
    first = start
    while first < end:
        after_marker = document._skip_marker(first)
        if after_marker != first:
            first = after_marker
        elif text[first].isspace():
            first += 1
        else:
            break
    last = end - 1
    while last >= first:
        if text[last].isspace():
            last -= 1
            continue
        if any(s <= last < e for s, e in document.marker_spans):
            last = next(s for s, e in document.marker_spans if s <= last < e) - 1
            continue
        break
    return first, max(first, last)


def is_table_quote(quote: str) -> bool:
    return any(line.strip().startswith("|") for line in quote.splitlines())


def content_words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if len(w) >= 5 and w not in STOPWORDS}


def _copied_run(question: str, quote: str) -> bool:
    question_words = _WORD.findall(question.lower())
    quote_words = _WORD.findall(quote.lower())
    if len(question_words) < COPY_RUN_WORDS:
        return False
    runs = {
        tuple(quote_words[i : i + COPY_RUN_WORDS])
        for i in range(len(quote_words) - COPY_RUN_WORDS + 1)
    }
    return any(
        tuple(question_words[i : i + COPY_RUN_WORDS]) in runs
        for i in range(len(question_words) - COPY_RUN_WORDS + 1)
    )


def validate_candidate(
    candidate: CandidateInput,
    documents: Mapping[str, DocumentText],
    *,
    closed_book: Callable[[str], str] | None = None,
    corpus_text: str | None = None,
) -> Verdict:
    """Accept or reject one candidate. ``closed_book`` answers the question without the document."""
    reasons: list[str] = []
    question = candidate.question.strip()
    if not question.endswith("?"):
        reasons.append("question does not end with '?'")

    if candidate.type == "unanswerable":
        if candidate.evidence:
            reasons.append("unanswerable questions carry no evidence")
        reasons.extend(_key_term_reasons(question, corpus_text or _joined(documents)))
        return _verdict(reasons, [])

    if not candidate.evidence:
        reasons.append("answerable question has no evidence quote")
        return _verdict(reasons, [])

    gold: list[GoldSpanModel] = []
    for evidence in candidate.evidence:
        document = documents.get(evidence.document)
        if document is None:
            reasons.append(f"unknown document {evidence.document}")
            continue
        if len(evidence.quote.strip()) < MIN_QUOTE_CHARS:
            reasons.append(f"evidence quote too short in {evidence.document}")
            continue
        try:
            gold.append(gold_for_quote(document, evidence.quote))
        except GoldError as exc:
            reasons.append(str(exc))
    if reasons:
        return _verdict(reasons, [])

    reasons.extend(_shape_reasons(candidate, gold))
    if any(_copied_run(question, evidence.quote) for evidence in candidate.evidence):
        reasons.append(f"question copies a run of {COPY_RUN_WORDS} words from its evidence")
    if closed_book is not None and not reasons:
        reasons.extend(_closed_book_reasons(question, candidate, closed_book))
    return _verdict(reasons, gold)


def _shape_reasons(candidate: CandidateInput, gold: list[GoldSpanModel]) -> list[str]:
    evidence = candidate.evidence
    if candidate.type == "factual" and len(evidence) != 1:
        return ["factual questions have exactly one evidence quote"]
    if candidate.type == "table" and not any(is_table_quote(e.quote) for e in evidence):
        return ["table question needs table rows (|) in its evidence"]
    if candidate.type == "multi_section":
        sections = {(g.document, g.section_prefix) for g in gold if g.section_prefix}
        if len(sections) < 2:
            return ["multi_section needs evidence from two sections"]
    if candidate.type == "cross_document" and len({e.document for e in evidence}) < 2:
        return ["cross_document needs evidence from two documents"]
    return []


def _closed_book_reasons(
    question: str, candidate: CandidateInput, closed_book: Callable[[str], str]
) -> list[str]:
    reply = closed_book(question).strip()
    if reply.upper().startswith("CANNOT"):
        return []
    evidence_words = set().union(*(content_words(e.quote) for e in candidate.evidence))
    if not evidence_words:
        return []
    overlap = len(evidence_words & content_words(reply)) / len(evidence_words)
    if overlap >= CLOSED_BOOK_OVERLAP:
        return [
            "trivially answerable without the document "
            f"(closed-book answer shares {overlap:.0%} of the evidence words)"
        ]
    return []


def _key_term_reasons(question: str, corpus_text: str) -> list[str]:
    terms = content_words(question) - GENERIC_TERMS
    if len(terms) < MIN_KEY_TERMS:
        return [f"too few distinctive key terms to check ({len(terms)})"]
    corpus_words = set(_WORD.findall(corpus_text.lower()))
    present = [t for t in terms if t in corpus_words]
    if len(present) / len(terms) >= KEY_TERM_SHARE:
        return [
            "key terms appear in the corpus "
            f"({len(present)} of {len(terms)}), so the corpus may answer it"
        ]
    return []


def _joined(documents: Mapping[str, DocumentText]) -> str:
    return "\n".join(document.text for document in documents.values())


def _verdict(reasons: list[str], gold: list[GoldSpanModel]) -> Verdict:
    return Verdict(ok=not reasons, reasons=reasons, gold=[] if reasons else gold)
