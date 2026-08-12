"""Scoring functions for the SIMXAI evaluation suite.

Two families of metrics:
- Parsing accuracy: deterministic comparison of the agent's actual tool call
  (name + arguments) against the ground truth recorded in test_cases.json.
- Faithfulness / contextualization: LLM-as-judge scoring, implemented in
  eval_llm_judge.py and exposed here via score_faithfulness/score_contextualization
  so runner.py has a single import surface.

Pure stdlib + the project's own JSON-friendly types. No LangGraph/FastAPI
imports, so this module can be unit tested without a running server.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# Parsing accuracy
# ---------------------------------------------------------------------------


@dataclass
class ArgComparison:
    """Result of comparing one tool call's arguments against ground truth."""

    matches: bool
    missing_keys: list[str] = field(default_factory=list)
    extra_keys: list[str] = field(default_factory=list)
    mismatched_keys: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class TurnResult:
    """Parsing-accuracy result for a single conversation turn."""

    turn_index: int
    user_message: str
    expected_tool: str | None
    actual_tool: str | None
    tool_name_correct: bool
    args_correct: bool | None  # None when expected_tool is None (nothing to compare)
    arg_comparison: ArgComparison | None
    expected_clarification: bool = False
    got_clarification: bool = False

    @property
    def turn_correct(self) -> bool:
        """A turn is fully correct if tool selection AND argument extraction match."""
        if self.expected_tool is None:
            if self.expected_clarification:
                return self.got_clarification and self.actual_tool is None
            return self.actual_tool is None
        return self.tool_name_correct and bool(self.args_correct)


@dataclass
class CaseResult:
    """Parsing-accuracy result for one full conversation (one or more turns)."""

    case_id: str
    level: str  # "single_turn" | "multi_turn"
    turns: list[TurnResult]

    @property
    def all_turns_correct(self) -> bool:
        return all(t.turn_correct for t in self.turns)

    @property
    def turn_accuracy(self) -> float:
        if not self.turns:
            return 0.0
        return sum(1 for t in self.turns if t.turn_correct) / len(self.turns)


_NUMERIC_TOLERANCE = 1e-6


def _numbers_close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-4, abs_tol=_NUMERIC_TOLERANCE)


def _values_equal(expected: Any, actual: Any) -> bool:
    """Loose equality: numeric strings/ints/floats compare by value, not type.

    The agent may extract "148" or 148 or 148.0 for the same feature; parsing
    accuracy should not penalize numeric-vs-string formatting differences that
    the backend's own coercion layer (prediction/inputs.py) treats as equivalent.
    """
    if expected is None or actual is None:
        return expected == actual

    if isinstance(expected, dict) and isinstance(actual, dict):
        return _compare_args(expected, actual).matches

    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        try:
            return _numbers_close(float(expected), float(actual))
        except (TypeError, ValueError):
            return False

    if isinstance(actual, (int, float)) and not isinstance(actual, bool):
        try:
            return _numbers_close(float(expected), float(actual))
        except (TypeError, ValueError):
            return False

    if isinstance(expected, str) and isinstance(actual, str):
        return expected.strip().lower() == actual.strip().lower()

    return expected == actual


def _compare_args(expected: dict[str, Any], actual: dict[str, Any]) -> ArgComparison:
    expected = expected or {}
    actual = actual or {}

    missing = [k for k in expected if k not in actual]
    extra = [k for k in actual if k not in expected]
    mismatched: dict[str, dict[str, Any]] = {}

    for key, expected_value in expected.items():
        if key in missing:
            continue
        actual_value = actual[key]
        if not _values_equal(expected_value, actual_value):
            mismatched[key] = {"expected": expected_value, "actual": actual_value}

    matches = not missing and not mismatched
    return ArgComparison(
        matches=matches,
        missing_keys=missing,
        extra_keys=extra,
        mismatched_keys=mismatched,
    )


def score_turn(
    *,
    turn_index: int,
    user_message: str,
    expected_tool: str | None,
    ground_truth_args: dict[str, Any] | None,
    actual_tool: str | None,
    actual_args: dict[str, Any] | None,
    expect_clarification: bool = False,
    got_clarification: bool = False,
) -> TurnResult:
    """Score one turn's tool-call parsing against ground truth."""
    tool_name_correct = actual_tool == expected_tool

    args_correct: bool | None = None
    arg_comparison: ArgComparison | None = None
    if expected_tool is not None:
        if tool_name_correct and actual_args is not None:
            arg_comparison = _compare_args(ground_truth_args or {}, actual_args)
            args_correct = arg_comparison.matches
        else:
            args_correct = False

    return TurnResult(
        turn_index=turn_index,
        user_message=user_message,
        expected_tool=expected_tool,
        actual_tool=actual_tool,
        tool_name_correct=tool_name_correct,
        args_correct=args_correct,
        arg_comparison=arg_comparison,
        expected_clarification=expect_clarification,
        got_clarification=got_clarification,
    )


def score_case(case_id: str, level: str, turn_results: list[TurnResult]) -> CaseResult:
    return CaseResult(case_id=case_id, level=level, turns=turn_results)


@dataclass
class ParsingReport:
    """Aggregate parsing-accuracy report across all evaluated cases."""

    cases: list[CaseResult]

    def _cases_at_level(self, level: str) -> list[CaseResult]:
        return [c for c in self.cases if c.level == level]

    def single_turn_accuracy(self) -> float:
        cases = self._cases_at_level("single_turn")
        if not cases:
            return 0.0
        turns = [t for c in cases for t in c.turns]
        return sum(1 for t in turns if t.turn_correct) / len(turns)

    def multi_turn_accuracy(self) -> float:
        cases = self._cases_at_level("multi_turn")
        if not cases:
            return 0.0
        turns = [t for c in cases for t in c.turns]
        return sum(1 for t in turns if t.turn_correct) / len(turns)

    def dialogue_level_accuracy(self) -> float:
        """Fraction of conversations where every turn was correct end to end."""
        if not self.cases:
            return 0.0
        return sum(1 for c in self.cases if c.all_turns_correct) / len(self.cases)

    def summary(self) -> dict[str, Any]:
        return {
            "single_turn_accuracy": round(self.single_turn_accuracy(), 4),
            "multi_turn_accuracy": round(self.multi_turn_accuracy(), 4),
            "dialogue_level_accuracy": round(self.dialogue_level_accuracy(), 4),
            "n_cases": len(self.cases),
            "n_turns": sum(len(c.turns) for c in self.cases),
        }


def build_parsing_report(case_results: list[CaseResult]) -> ParsingReport:
    return ParsingReport(cases=case_results)


# ---------------------------------------------------------------------------
# Faithfulness / contextualization (LLM-as-judge) — thin re-export
# ---------------------------------------------------------------------------
# Implemented in eval_llm_judge.py to keep the judge-LLM plumbing (prompting,
# provider setup) separate from this module's pure scoring/aggregation logic.
# Imported lazily to avoid requiring langchain provider packages just to run
# parsing-accuracy-only evaluations.


def score_faithfulness(*args, **kwargs):
    from evaluation.eval_llm_judge import score_faithfulness as _impl

    return _impl(*args, **kwargs)


def score_contextualization(*args, **kwargs):
    from evaluation.eval_llm_judge import score_contextualization as _impl

    return _impl(*args, **kwargs)
