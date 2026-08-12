"""Parsing accuracy report generation (Milestone 4, Task 6 / issue #35).

Turns a list of metrics.CaseResult into the human-readable report described
in the milestone plan: separate single-turn and multi-turn accuracy figures,
plus a breakdown of exactly which turns failed and why (wrong tool selected
vs. right tool but wrong/missing arguments), so a thesis write-up or a CI
gate can point at concrete failures instead of just a percentage.

Targets from mile_stone_and_techstack.md:
    single-turn  >= 86%
    multi-turn   >= 88%
    dialogue-level >= 92.5%
"""

from __future__ import annotations

from dataclasses import dataclass

from evaluation.metrics import CaseResult, ParsingReport, TurnResult, build_parsing_report

TARGETS = {
    "single_turn_accuracy": 0.86,
    "multi_turn_accuracy": 0.88,
    "dialogue_level_accuracy": 0.925,
}


@dataclass
class FailureDetail:
    case_id: str
    turn_index: int
    user_message: str
    reason: str  # "wrong_tool" | "missing_args" | "wrong_args" | "expected_no_tool_but_called_one" | "expected_tool_but_none_called" | "missed_clarification"
    expected_tool: str | None
    actual_tool: str | None
    detail: str


def _classify_failure(turn: TurnResult) -> FailureDetail | None:
    if turn.turn_correct:
        return None

    if turn.expected_tool is None:
        if turn.expected_clarification and not turn.got_clarification:
            reason = "missed_clarification"
            detail = "Expected a clarifying question; agent proceeded without one."
        elif turn.actual_tool is not None:
            reason = "expected_no_tool_but_called_one"
            detail = f"Expected no tool call; agent called '{turn.actual_tool}'."
        else:
            reason = "unexpected_mismatch"
            detail = "Turn marked incorrect for an unrecognized reason."
    elif turn.actual_tool is None:
        reason = "expected_tool_but_none_called"
        detail = f"Expected tool '{turn.expected_tool}'; agent called no tool."
    elif not turn.tool_name_correct:
        reason = "wrong_tool"
        detail = f"Expected '{turn.expected_tool}', agent called '{turn.actual_tool}'."
    else:
        reason = "wrong_args"
        comp = turn.arg_comparison
        parts = []
        if comp:
            if comp.missing_keys:
                parts.append(f"missing keys: {comp.missing_keys}")
            if comp.mismatched_keys:
                parts.append(f"mismatched: {comp.mismatched_keys}")
            if comp.extra_keys:
                parts.append(f"unexpected extra keys: {comp.extra_keys}")
        detail = "; ".join(parts) if parts else "Arguments did not match ground truth."

    return FailureDetail(
        case_id="",  # filled in by caller, which knows the case id
        turn_index=turn.turn_index,
        user_message=turn.user_message,
        reason=reason,
        expected_tool=turn.expected_tool,
        actual_tool=turn.actual_tool,
        detail=detail,
    )


def collect_failures(case_results: list[CaseResult]) -> list[FailureDetail]:
    failures: list[FailureDetail] = []
    for case in case_results:
        for turn in case.turns:
            failure = _classify_failure(turn)
            if failure is not None:
                failure.case_id = case.case_id
                failures.append(failure)
    return failures


def build_parsing_accuracy_report(case_results: list[CaseResult]) -> dict:
    """Full report: aggregate numbers, pass/fail against thesis targets, and
    a failure breakdown grouped by cause."""
    report: ParsingReport = build_parsing_report(case_results)
    summary = report.summary()

    targets_met = {
        key: {
            "target": TARGETS[key],
            "actual": summary[key],
            "met": summary[key] >= TARGETS[key],
        }
        for key in TARGETS
    }

    failures = collect_failures(case_results)
    failures_by_reason: dict[str, int] = {}
    for f in failures:
        failures_by_reason[f.reason] = failures_by_reason.get(f.reason, 0) + 1

    return {
        "summary": summary,
        "targets": targets_met,
        "all_targets_met": all(t["met"] for t in targets_met.values()),
        "n_failures": len(failures),
        "failures_by_reason": failures_by_reason,
        "failures": [
            {
                "case_id": f.case_id,
                "turn_index": f.turn_index,
                "user_message": f.user_message,
                "reason": f.reason,
                "expected_tool": f.expected_tool,
                "actual_tool": f.actual_tool,
                "detail": f.detail,
            }
            for f in failures
        ],
    }


def format_report_text(report: dict) -> str:
    """Plain-text rendering for terminal / CI log output."""
    lines = ["=== Parsing Accuracy Report ===", ""]
    for key, info in report["targets"].items():
        status = "PASS" if info["met"] else "FAIL"
        lines.append(f"[{status}] {key}: {info['actual']:.2%} (target {info['target']:.2%})")

    lines.append("")
    lines.append(f"Total failures: {report['n_failures']}")
    for reason, count in report["failures_by_reason"].items():
        lines.append(f"  - {reason}: {count}")

    if report["failures"]:
        lines.append("")
        lines.append("--- Failure detail ---")
        for f in report["failures"]:
            lines.append(
                f"[{f['case_id']} turn {f['turn_index']}] {f['reason']}: {f['detail']}"
            )

    return "\n".join(lines)
