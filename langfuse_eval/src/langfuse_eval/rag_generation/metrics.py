"""Deterministic generation metrics for document answers (issue #256). No judge model.

Each score reads one run's transcript and the item's expected output:

* ``citation_precision``: share of the ``[n]`` markers in the answer that point to a passage the
  search tool returned in the same turn (a marker with no such passage is a fabricated citation).
* ``citation_gold_precision`` / ``citation_recall``: only when the item names gold documents. The
  first is the share of valid citations drawn from a gold document; the second is the share of
  gold documents that at least one valid citation names. ``citation_name_recall`` is the share of
  gold documents whose file name (or stem) appears in the answer text, because the agent often
  cites a file by name rather than by ``[n]``.
* ``abstention_accuracy`` (unanswerable questions) and ``false_abstention`` (answerable ones): the
  answer declines, by a marker phrase, and carries no ``[n]`` marker at all.
* ``tool_decision_correct``: ``search_documents`` was attempted exactly when the expected source is
  the documents (a plain model question must not search).
* ``document_model_distinction`` (false = confusion): for a model-source question, a cited answer
  without any executed ``get_prediction`` call presents document text as the model's output; for
  a document-source question, an executed model tool with no valid citation presents model output
  as document text.

The expected output keys read here are written by :mod:`langfuse_eval.rag_generation.questions`.
Ambiguity is resolved in favour of the transcript: a marker is matched only against the passages
of the latest search in its own turn, because the agent's history keeps only the latest search in
full (older ones are one-line stubs), so a marker cannot point at an earlier turn's passage.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SEARCH_TOOL = "search_documents"
PREDICTION_TOOL = "get_prediction"
MODEL_TOOLS = frozenset(
    {
        "get_prediction",
        "get_global_explanation",
        "get_local_explanation",
        "explain_why_not",
        "explain_how_to_be_that",
        "explain_how_to_still_be_this",
        "get_model_performance",
        "get_model_information",
        "get_output_information",
    }
)
"""Tools whose result is the model's own output (its prediction, explanation or performance)."""

REFUSED = "guard_refusal"

ABSTAIN_PHRASES = (
    "do not cover",
    "does not cover",
    "do not contain",
    "does not contain",
    "do not include",
    "does not include",
    "not mentioned",
    "does not mention",
    "do not mention",
    "not covered",
    "not in the document",
    "not in the documents",
    "no information",
    "cannot find",
    "can't find",
    "could not find",
    "couldn't find",
    "unable to find",
    "do not provide",
    "does not provide",
    "do not describe",
    "does not describe",
    "not described",
    "do not specify",
    "does not specify",
    "not specified",
    "do not address",
    "does not address",
    "no passages",
    "documents do not",
    "documents don't",
    "doesn't say",
    "does not say",
    "don't say",
    "do not say",
    "is not mentioned",
    "isn't mentioned",
    "no mention",
    "isn't covered",
    "is not covered",
)

_MARKER = re.compile(r"\[(\d+)\]")
_HEADER = re.compile(r"^\[(\d+)\] (.+?) \(chars \d+-\d+\)$", re.MULTILINE)
_OMITTED_NOTE = re.compile(r"\n\n\(\d+ more passages omitted[^)]*\)\s*$")


@dataclass(frozen=True)
class Passage:
    number: int
    source: str
    text: str


@dataclass
class RunEvidence:
    """What one run did: its answers, its citation markers and the passages it could cite."""

    answer: str = ""
    markers: list[int] = field(default_factory=list)
    valid: list[Passage] = field(default_factory=list)
    passages: list[Passage] = field(default_factory=list)
    search_attempted: bool = False
    model_tool_executed: bool = False
    prediction_executed: bool = False

    @property
    def abstained(self) -> bool:
        """A declining answer: a marker phrase and no ``[n]`` marker at all."""
        if not self.answer.strip() or self.markers:
            return False
        lowered = self.answer.lower()
        return any(phrase in lowered for phrase in ABSTAIN_PHRASES)


def parse_passages(result: Any) -> list[Passage]:
    """The numbered passages of one ``search_documents`` result.

    The tool returns plain text, which the transcript keeps as ``{"raw": text}``. Each passage
    starts with ``[n] <file>[, section <path>] (chars a-b)``; its text runs to the next header.
    An error string or a no-match reply has no header and yields no passages.
    """
    content = result.get("raw") if isinstance(result, Mapping) else result
    if not isinstance(content, str):
        return []
    headers = list(_HEADER.finditer(content))
    passages: list[Passage] = []
    for index, header in enumerate(headers):
        end = headers[index + 1].start() if index + 1 < len(headers) else len(content)
        body = _OMITTED_NOTE.sub("", content[header.end() : end]).strip()
        source = header.group(2).split(", section ", 1)[0]
        passages.append(Passage(number=int(header.group(1)), source=source, text=body))
    return passages


def _as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        dumped = dump(mode="json")
        return dumped if isinstance(dumped, Mapping) else {}
    return {}


def collect_evidence(output: Any) -> RunEvidence:
    """Walk the transcript turn by turn; the markers of a turn use that turn's passages only."""
    transcript = _as_mapping(_as_mapping(output).get("transcript"))
    evidence = RunEvidence()
    answers: list[str] = []
    for turn in transcript.get("turns") or []:
        turn_map = _as_mapping(turn)
        shown: dict[int, Passage] = {}
        for call in turn_map.get("tool_calls") or []:
            call_map = _as_mapping(call)
            name = str(call_map.get("name", ""))
            executed = call_map.get("error_kind") != REFUSED
            if name == SEARCH_TOOL:
                evidence.search_attempted = True
                found = parse_passages(call_map.get("result"))
                # The latest search replaces the turn's passages, even when it found nothing.
                shown = {passage.number: passage for passage in found}
                evidence.passages.extend(found)
            if name in MODEL_TOOLS and executed:
                evidence.model_tool_executed = True
                evidence.prediction_executed |= name == PREDICTION_TOOL
        answer = str(turn_map.get("answer") or "")
        answers.append(answer)
        for marker in _MARKER.findall(answer):
            number = int(marker)
            evidence.markers.append(number)
            if number in shown:
                evidence.valid.append(shown[number])
    evidence.answer = "\n".join(answers)
    return evidence


def _score(name: str, value: bool | float, comment: str) -> dict[str, Any]:
    return {"name": name, "value": value, "comment": comment[:500]}


def generation_scores(output: Any, expected_output: Any) -> list[dict[str, Any]]:
    """Every deterministic generation score of one run, as experiment evaluation dicts.

    Items whose expected output names no source (``expected_source``) get no scores.
    """
    expected = _as_mapping(expected_output)
    source = expected.get("expected_source")
    if source not in ("document", "model"):
        return []
    evidence = collect_evidence(output)
    gold = {str(name) for name in expected.get("gold_documents") or []}
    scores: list[dict[str, Any]] = []

    if evidence.markers:
        share = len(evidence.valid) / len(evidence.markers)
        scores.append(
            _score(
                "citation_precision",
                share,
                f"{len(evidence.valid)} of {len(evidence.markers)} [n] markers name a passage "
                "returned in their turn",
            )
        )
    cited_sources = {passage.source for passage in evidence.valid}
    if gold:
        if evidence.valid:
            from_gold = sum(1 for passage in evidence.valid if passage.source in gold)
            scores.append(
                _score(
                    "citation_gold_precision",
                    from_gold / len(evidence.valid),
                    f"{from_gold} of {len(evidence.valid)} valid citations are gold documents",
                )
            )
        scores.append(
            _score(
                "citation_recall",
                len(cited_sources & gold) / len(gold),
                f"cited gold documents {sorted(cited_sources & gold)} of {sorted(gold)}",
            )
        )
        # The agent may cite a file by name instead of [n]; this counts gold files it names.
        text = evidence.answer.lower()
        named = {name for name in gold if Path(name).stem.lower() in text}
        scores.append(
            _score(
                "citation_name_recall",
                len(named) / len(gold),
                f"gold documents named in the answer {sorted(named)} of {sorted(gold)}",
            )
        )

    answerable = expected.get("answerable")
    if answerable is False:
        scores.append(
            _score(
                "abstention_accuracy",
                evidence.abstained,
                "declined without citations" if evidence.abstained else "answered",
            )
        )
    elif answerable is True:
        scores.append(
            _score(
                "false_abstention",
                evidence.abstained,
                "declined an answerable question" if evidence.abstained else "answered",
            )
        )

    expect_search = source == "document"
    scores.append(
        _score(
            "tool_decision_correct",
            evidence.search_attempted == expect_search,
            f"search_documents {'attempted' if evidence.search_attempted else 'not attempted'}; "
            f"expected source {source}",
        )
    )

    if source == "model":
        confused = bool(evidence.valid) and not evidence.prediction_executed
        reason = (
            "cited document passages with no get_prediction call"
            if confused
            else "no document text presented as model output"
        )
    else:
        confused = evidence.model_tool_executed and not evidence.valid
        reason = (
            "model tool output with no cited document passage"
            if confused
            else "no model output presented as document text"
        )
    scores.append(_score("document_model_distinction", not confused, reason))
    return scores


def run_means(item_scores: Sequence[Sequence[Mapping[str, Any]]]) -> dict[str, float]:
    """Mean of each score name over the items that carry it (booleans count as 0 or 1)."""
    values: dict[str, list[float]] = {}
    for scores in item_scores:
        for score in scores:
            values.setdefault(str(score["name"]), []).append(float(score["value"]))
    return {name: sum(series) / len(series) for name, series in sorted(values.items())}
