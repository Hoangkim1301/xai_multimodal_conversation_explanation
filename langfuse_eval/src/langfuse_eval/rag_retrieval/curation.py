"""Curating drafted candidates: validate, select by type share, write questions.yaml, verify.

Selection is seeded (``SELECTION_SEED``) so a rebuild from the same candidates gives the same
questions. The verification sheet is a seeded, type-balanced sample for the human reviewer; the
``verify-apply`` step reads the reviewer's checkboxes back into ``verified``.
"""

from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from langfuse_eval.rag_retrieval.authoring import (
    CandidateInput,
    DocumentText,
    validate_candidate,
)
from langfuse_eval.rag_retrieval.corpus import Corpus
from langfuse_eval.rag_retrieval.experiment import TYPE_ORDER
from langfuse_eval.rag_retrieval.questions import EvidenceQuote, Question

SELECTION_SEED = 255
SHEET_SEED = 255
SHEET_PER_TYPE = 8
# Share of the final set per type (issue #255: ~45/15/15/10/15 percent) and the total size.
TARGET_SHARES = {
    "factual": 0.45,
    "table": 0.15,
    "multi_section": 0.15,
    "cross_document": 0.10,
    "unanswerable": 0.15,
}
TOTAL_QUESTIONS = 135
ID_PREFIX = {
    "factual": "fact",
    "table": "table",
    "multi_section": "multi",
    "cross_document": "cross",
    "unanswerable": "unans",
}
FILE_HEADER = (
    "# Retrieval questions for issue #255 (corpus: rag_retrieval/corpus.yaml).\n"
    "# Drafted by an LLM from the VLM-parsed markdown and checked by code (authoring.py): every\n"
    "# evidence quote occurs verbatim in its document, and gold spans are derived from the quote.\n"
    "# verified: false until a human marks the question in verification_sheet.md and runs\n"
    "# `rag-retrieval verify-apply`. Unverified questions are not a benchmark result.\n"
)
SHEET_HEADER = (
    "# Verification sheet (issue #255)\n\n"
    "Mark each question once: tick exactly one of correct, wrong or ambiguous. Then run\n"
    "`simxai-langfuse-eval rag-retrieval verify-apply <this file>`. Judge the question\n"
    "against its evidence and the document: correct means the evidence answers it and the\n"
    "gold location is the passage (for unanswerable: the document does not answer it).\n"
)
_CHECKBOX = re.compile(r"\[( |x|X)\]\s*(correct|wrong|ambiguous)", re.IGNORECASE)
_ITEM = re.compile(r"^###\s+\d+\.\s+`([a-z0-9][a-z0-9-]*)`", re.MULTILINE)


def document_name_for(stem_to_file: Mapping[str, str], markdown_path: Path) -> str:
    """The served file name of an exported markdown (``shap.md`` is ``shap.pdf``)."""
    return stem_to_file.get(markdown_path.stem, markdown_path.stem + ".pdf")


def load_documents(markdown_dir: Path, corpus: Corpus) -> dict[str, DocumentText]:
    stem_to_file = {Path(doc.file).stem: doc.file for doc in corpus.documents}
    documents = {}
    for path in sorted(markdown_dir.glob("*.md")):
        name = document_name_for(stem_to_file, path)
        documents[name] = DocumentText.from_markdown(name, path.read_text(encoding="utf-8"))
    return documents


def validate_drafts(
    drafts: Iterable[Mapping[str, Any]],
    documents: Mapping[str, DocumentText],
    *,
    drafted_by: str,
    closed_book: Callable[[str], str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Accepted candidates (with gold) and rejected ones (with reasons)."""
    corpus_text = "\n".join(document.text for document in documents.values())
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen_questions: set[str] = set()
    for draft in drafts:
        try:
            candidate = CandidateInput(
                question=draft.get("question", ""),
                type=draft.get("type", ""),
                evidence=[EvidenceQuote(**e) for e in draft.get("evidence", [])],
                drafted_by=drafted_by,
            )
        except (ValueError, TypeError) as exc:
            rejected.append({**draft, "reasons": [f"malformed draft: {exc}"]})
            continue
        key = " ".join(candidate.question.lower().split())
        if key in seen_questions:
            rejected.append({**draft, "reasons": ["duplicate question"]})
            continue
        verdict = validate_candidate(
            candidate, documents, closed_book=closed_book, corpus_text=corpus_text
        )
        if not verdict.ok:
            rejected.append({**draft, "reasons": verdict.reasons})
            continue
        seen_questions.add(key)
        accepted.append(
            {
                "question": candidate.question.strip(),
                "type": candidate.type,
                "evidence": [e.model_dump() for e in candidate.evidence],
                "gold": [g.model_dump(mode="json") for g in verdict.gold],
                "drafted_by": drafted_by,
                "window": draft.get("window", ""),
            }
        )
    return accepted, rejected


def select_questions(
    accepted: Sequence[Mapping[str, Any]],
    *,
    total: int = TOTAL_QUESTIONS,
    shares: Mapping[str, float] = TARGET_SHARES,
    seed: int = SELECTION_SEED,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Pick the target count per type from the accepted candidates. Returns (picked, shortfall)."""
    by_type: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for entry in sorted(accepted, key=lambda e: (e["type"], e["question"])):
        by_type[entry["type"]].append(entry)
    rng = random.Random(seed)  # noqa: S311 - sampling, not security
    picked: list[dict[str, Any]] = []
    shortfall: dict[str, int] = {}
    for question_type in TYPE_ORDER:
        wanted = round(total * shares[question_type])
        pool = list(by_type.get(question_type, []))
        rng.shuffle(pool)
        chosen = pool[:wanted]
        if len(chosen) < wanted:
            shortfall[question_type] = wanted - len(chosen)
        picked.extend(dict(entry) for entry in chosen)
    return picked, shortfall


def assign_ids(
    entries: Sequence[dict[str, Any]], existing: Mapping[str, Question] | None = None
) -> list[Question]:
    """Ids in sorted order. A question already in ``existing`` (by text) keeps its id and its
    ``verified`` flag; new ones continue after the highest number used for their type."""
    known = existing or {}
    counters: Counter[str] = Counter()
    for question in known.values():
        number = int(question.id.rsplit("-", 1)[1])
        counters[question.type] = max(counters[question.type], number)
    questions = []
    for entry in sorted(entries, key=lambda e: (TYPE_ORDER.index(e["type"]), e["question"])):
        previous = known.get(entry["question"])
        if previous is not None:
            question_id, verified = previous.id, previous.verified
        else:
            counters[entry["type"]] += 1
            question_id = f"{ID_PREFIX[entry['type']]}-{counters[entry['type']]:03d}"
            verified = False
        questions.append(
            Question.model_validate(
                {
                    "id": question_id,
                    "question": entry["question"],
                    "type": entry["type"],
                    "gold": entry["gold"],
                    "evidence": entry["evidence"],
                    "drafted_by": entry["drafted_by"],
                    "verified": verified,
                }
            )
        )
    return questions


def dump_questions(questions: Sequence[Question]) -> str:
    payload = {
        "questions": [
            {
                "id": q.id,
                "question": q.question,
                "type": q.type,
                "gold": [g.model_dump(mode="json", exclude_none=True) for g in q.gold],
                "evidence": [e.model_dump() for e in q.evidence],
                "drafted_by": q.drafted_by,
                "verified": q.verified,
            }
            for q in questions
        ]
    }
    body = yaml.safe_dump(
        payload, sort_keys=False, allow_unicode=True, width=120, default_flow_style=False
    )
    return FILE_HEADER + body


def write_questions(path: Path, questions: Sequence[Question]) -> None:
    path.write_text(dump_questions(questions), encoding="utf-8")


def verified_share(questions: Sequence[Question]) -> dict[str, Any]:
    per_type = {}
    for question_type in TYPE_ORDER:
        of_type = [q for q in questions if q.type == question_type]
        verified = sum(q.verified for q in of_type)
        per_type[question_type] = {"verified": verified, "total": len(of_type)}
    total = len(questions)
    verified_total = sum(q.verified for q in questions)
    return {
        "verified": verified_total,
        "total": total,
        "share": round(verified_total / total, 4) if total else 0.0,
        "per_type": per_type,
    }


def stratified_sample(
    questions: Sequence[Question], *, per_type: int = SHEET_PER_TYPE, seed: int = SHEET_SEED
) -> list[Question]:
    rng = random.Random(seed)  # noqa: S311 - sampling, not security
    sample: list[Question] = []
    for question_type in TYPE_ORDER:
        pool = sorted((q for q in questions if q.type == question_type), key=lambda q: q.id)
        sample.extend(rng.sample(pool, min(per_type, len(pool))))
    return sample


def _quote_block(quote: str) -> str:
    return "\n".join("> " + line if line else ">" for line in quote.splitlines())


def _where(question: Question) -> str:
    if not question.gold:
        return "no gold (unanswerable)"
    parts = []
    for gold in question.gold:
        pages = (
            f"p. {gold.page_start}"
            if gold.page_start == gold.page_end
            else f"pp. {gold.page_start}-{gold.page_end}"
        )
        section = f", section `{gold.section_prefix}`" if gold.section_prefix else ""
        parts.append(f"{gold.document}, {pages}{section}")
    return "; ".join(parts)


def verification_sheet(questions: Sequence[Question]) -> str:
    sample = stratified_sample(questions)
    lines = [
        SHEET_HEADER,
        f"{len(sample)} questions (seed {SHEET_SEED}, {SHEET_PER_TYPE} per type).\n",
    ]
    for number, question in enumerate(sample, start=1):
        lines.append(f"### {number}. `{question.id}`\n")
        lines.append(f"**Type:** {question.type}\n")
        lines.append(f"**Question:** {question.question}\n")
        if question.evidence:
            for evidence in question.evidence:
                lines.append(f"**Evidence** ({evidence.document}):\n")
                lines.append(_quote_block(evidence.quote) + "\n")
        else:
            lines.append(
                "**Evidence:** none (unanswerable: check the document does not answer it)\n"
            )
        lines.append(f"**Where:** {_where(question)}\n")
        lines.append("- [ ] correct  [ ] wrong  [ ] ambiguous\n")
    return "\n".join(lines)


def read_sheet(sheet_text: str) -> dict[str, str]:
    """Map question id to its one ticked verdict (``correct``, ``wrong`` or ``ambiguous``).

    Blocks with no tick are left out; a block with two ticks is an error.
    """
    starts = [(m.start(), m.group(1)) for m in _ITEM.finditer(sheet_text)]
    verdicts: dict[str, str] = {}
    for index, (start, question_id) in enumerate(starts):
        end = starts[index + 1][0] if index + 1 < len(starts) else len(sheet_text)
        ticks = [
            m.group(2).lower()
            for m in _CHECKBOX.finditer(sheet_text[start:end])
            if m.group(1).lower() == "x"
        ]
        if len(ticks) > 1:
            raise ValueError(f"{question_id}: more than one verdict is ticked")
        if ticks:
            verdicts[question_id] = ticks[0]
    return verdicts


def apply_sheet(
    questions: Sequence[Question], verdicts: Mapping[str, str]
) -> tuple[list[Question], list[str]]:
    """Set ``verified`` from the reviewer's verdicts. Unknown ids are reported, not guessed."""
    known = {q.id for q in questions}
    unknown = sorted(set(verdicts) - known)
    updated = []
    for question in questions:
        verdict = verdicts.get(question.id)
        if verdict is None:
            updated.append(question)
            continue
        updated.append(question.model_copy(update={"verified": verdict == "correct"}))
    return updated, unknown
