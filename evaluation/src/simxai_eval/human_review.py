from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from simxai_eval.artifacts import ArtifactWriter
from simxai_eval.contracts import (
    ArgumentExpectation,
    CaseStatus,
    FinalCaseResult,
    RunSummary,
    Scenario,
)
from simxai_eval.events import ObservedToolCall, ObservedTrace, ObservedTurn

RESULT_PREVIEW_CHARS = 800

_STATUS_ICONS = {
    CaseStatus.PASSED: "✅",
    CaseStatus.FAILED: "❌",
    CaseStatus.NEEDS_HUMAN_REVIEW: "🔍",
}
# Failures first, then cases needing a human look, then everything that passed.
_STATUS_ORDER = {
    CaseStatus.FAILED: 0,
    CaseStatus.INFRASTRUCTURE_FAILURE: 1,
    CaseStatus.EVALUATOR_FAILURE: 2,
    CaseStatus.NEEDS_HUMAN_REVIEW: 3,
}


@dataclass(frozen=True)
class CaseReview:
    """Everything a reviewer needs for one case, joined from existing artifacts."""

    scenario: Scenario
    result: FinalCaseResult
    trace: ObservedTrace
    repetition: int = 1


def _icon(status: CaseStatus) -> str:
    return _STATUS_ICONS.get(status, "⚠️")


def _inline(value: Any) -> str:
    return f"`{json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)}`"


def _quote(text: str) -> list[str]:
    return [f"> {line}" if line else ">" for line in text.splitlines()] or ["> _(empty)_"]


def _describe_argument(expectation: ArgumentExpectation) -> str:
    mode = expectation.mode.value
    if expectation.source_path:
        return f"`{expectation.path}` {mode} from `{expectation.source_path}`"
    if expectation.tolerance is not None:
        expected = _inline(expectation.expected)
        return f"`{expectation.path}` {mode} {expected} ±{expectation.tolerance}"
    return f"`{expectation.path}` {mode} {_inline(expectation.expected)}"


def _expected_lines(scenario: Scenario, turn_index: int) -> list[str]:
    lines = [f"- Expected action: `{scenario.turns[turn_index].expect.action}`"]
    for call in scenario.oracle.trajectory.required_calls:
        if call.turn_index not in (None, turn_index):
            continue
        model = f" on model `{call.selected_model_id}`" if call.selected_model_id else ""
        lines.append(f"- Required call: `{call.name}`{model}")
        lines.extend(f"  - {_describe_argument(argument)}" for argument in call.arguments)
    response = scenario.oracle.response
    applicable = [response, *[t for t in response.turn_expectations if t.turn_index == turn_index]]
    for oracle in applicable:
        if oracle.required_fact_paths:
            paths = ", ".join(f"`{path}`" for path in oracle.required_fact_paths)
            lines.append(f"- Answer must state facts from: {paths}")
        if oracle.forbidden_phrases:
            phrases = ", ".join(f"`{phrase}`" for phrase in oracle.forbidden_phrases)
            lines.append(f"- Answer must not contain: {phrases}")
        if oracle.forbidden_claim_types:
            claims = ", ".join(f"`{claim}`" for claim in oracle.forbidden_claim_types)
            lines.append(f"- Forbidden claim types: {claims}")
    return lines


def _call_line(call: ObservedToolCall) -> str:
    model = f" on model `{call.selected_model_id}`" if call.selected_model_id else ""
    return f"- Tool call: `{call.name}`{model} with {_inline(call.arguments)}"


def _actual_lines(turn: ObservedTurn | None) -> list[str]:
    if turn is None:
        return ["- _Turn was not reached._"]
    lines = [_call_line(call) for call in turn.tool_calls] or ["- Tool calls: none"]
    for result in turn.tool_results:
        preview = json.dumps(result.payload, ensure_ascii=False, default=str)
        if len(preview) > RESULT_PREVIEW_CHARS:
            preview = preview[:RESULT_PREVIEW_CHARS] + " …(truncated)"
        lines.append(f"- Result of `{result.name}`: `{preview.replace('`', chr(39))}`")
    lines.extend(f"- Error: {error}" for error in turn.errors)
    return lines


def _render_case(review: CaseReview) -> list[str]:
    scenario, result = review.scenario, review.result
    lines = [
        f"### {_icon(result.status)} {scenario.id} — {scenario.title}",
        "",
        f"- Status: **{result.status.value}** · score `{result.combined_points:.1f}/100` · "
        f"difficulty `{scenario.difficulty.value}` · severity `{scenario.severity.value}` · "
        f"repetition `{review.repetition}`",
        f"- Modalities: {', '.join(scenario.modalities)}",
    ]
    if scenario.setup.models:
        models = ", ".join(f"`{m.alias}` = {m.catalog_name}" for m in scenario.setup.models)
        lines.append(f"- Models required: {models}")
    else:
        lines.append("- Models required: none declared")
    if scenario.setup.attachments:
        attachments = ", ".join(f"`{a.alias}` ({a.path})" for a in scenario.setup.attachments)
        lines.append(f"- Attachments: {attachments}")
    if scenario.oracle.trajectory.forbidden_calls:
        forbidden = ", ".join(f"`{name}`" for name in scenario.oracle.trajectory.forbidden_calls)
        lines.append(f"- Forbidden calls (whole case): {forbidden}")
    if scenario.oracle.trajectory.require_clarification:
        lines.append("- Agent must ask for clarification before using tools")

    for index, turn in enumerate(scenario.turns):
        observed = review.trace.turns[index] if index < len(review.trace.turns) else None
        lines.extend(["", f"#### Turn {index + 1}", "", "**Question**", ""])
        lines.extend(_quote(turn.user.text))
        if turn.user.attachments:
            lines.append(f"\nAttachments: {', '.join(f'`{a}`' for a in turn.user.attachments)}")
        lines.extend(["", "**Expected**", "", *_expected_lines(scenario, index)])
        lines.extend(["", "**Actual**", "", *_actual_lines(observed)])
        lines.extend(["", "**Generated answer**", ""])
        lines.extend(_quote(observed.final_answer if observed else ""))

    lines.extend(["", "**Verdict details**", ""])
    if result.deterministic.hard_failures:
        lines.extend(
            f"- ❌ `{failure.kind}`: {failure.description}"
            for failure in result.deterministic.hard_failures
        )
    else:
        lines.append("- No hard failures")
    lines.extend(
        f"- `{component.name}`: {component.points:.1f}/{component.max_points:.1f}"
        for component in result.deterministic.components
    )
    for evaluation in result.semantic:
        lines.append(
            f"- Semantic `{evaluation.evaluator_id}`: {evaluation.status.value}, "
            f"{evaluation.total_points:.1f}/30"
        )
        lines.extend(
            f"  - -{item.points:.1f} `{item.criterion}`: {item.reason}"
            for item in evaluation.deductions
        )
    return [*lines, "", "---", ""]


def render_human_review(summary: RunSummary, reviews: list[CaseReview]) -> str:
    ordered = sorted(
        reviews,
        key=lambda review: (_STATUS_ORDER.get(review.result.status, 4), review.scenario.id),
    )
    lines = [
        f"# Human review: {summary.run_id}",
        "",
        f"- Suite: `{summary.suite}` · run verdict: **{summary.status.value}** · "
        f"cases: `{len(reviews)}`",
        "- Failed and uncertain cases come first. Each case shows the question, what was "
        "expected, what the agent actually did, and the answer it generated.",
        "",
        "## Summary",
        "",
        "| | Case | Title | Difficulty | Score | Status |",
        "|---|---|---|---|---|---|",
    ]
    lines.extend(
        f"| {_icon(review.result.status)} | {review.scenario.id} | {review.scenario.title} | "
        f"{review.scenario.difficulty.value} | {review.result.combined_points:.1f} | "
        f"{review.result.status.value} |"
        for review in ordered
    )
    lines.extend(["", "## Cases", ""])
    for review in ordered:
        lines.extend(_render_case(review))
    return "\n".join(lines)


def write_human_review(summary: RunSummary, reviews: list[CaseReview], artifact_dir: Path) -> Path:
    return ArtifactWriter(artifact_dir).write_text(
        "human-review.md", render_human_review(summary, reviews)
    )
