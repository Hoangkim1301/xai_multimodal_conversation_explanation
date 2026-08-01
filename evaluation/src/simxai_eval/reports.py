from __future__ import annotations

import json
from pathlib import Path

from simxai_eval.artifacts import ArtifactWriter
from simxai_eval.contracts import FinalCaseResult, RunSummary


def render_case_markdown(
    result: FinalCaseResult,
    *,
    reproduce_command: str,
) -> str:
    lines = [
        f"# Evaluation verdict: {result.status.value.upper()}",
        "",
        f"- Scenario: `{result.scenario_id}`",
        f"- Repetition: `{result.repetition}`",
        f"- Combined score: `{result.combined_points:.2f}/100`",
        f"- Deterministic score: `{result.deterministic.total_points:.2f}/70`",
        "",
        "## Hard failures",
        "",
    ]
    if result.deterministic.hard_failures:
        for failure in result.deterministic.hard_failures:
            evidence = ", ".join(f"`{item}`" for item in failure.evidence) or "none"
            lines.append(
                f"- `{failure.kind}`: {failure.description} (evidence: {evidence})"
            )
    else:
        lines.append("- None")

    lines.extend(["", "## Deterministic breakdown", ""])
    for component in result.deterministic.components:
        lines.append(
            f"- `{component.name}`: {component.points:.2f}/{component.max_points:.2f}"
        )
        for evidence in component.evidence:
            lines.append(f"  - Evidence: `{evidence}`")

    lines.extend(["", "## Semantic evaluators", ""])
    if result.semantic:
        for evaluation in result.semantic:
            provenance = json.dumps(
                evaluation.provenance,
                sort_keys=True,
                separators=(",", ":"),
            )
            lines.append(
                f"- `{evaluation.evaluator_id}`: {evaluation.status.value}, "
                f"{evaluation.total_points:.2f}/30, provenance `{provenance}`"
            )
            if evaluation.error:
                lines.append(f"  - Error: {evaluation.error}")
            for deduction in evaluation.deductions:
                evidence = ", ".join(f"`{item}`" for item in deduction.evidence)
                lines.append(
                    f"  - `{deduction.criterion}`: -{deduction.points:.2f}; "
                    f"{deduction.reason}; evidence {evidence or 'none'}"
                )
    else:
        lines.append("- Not run")

    lines.extend(
        [
            "",
            "## Reproduce",
            "",
            "```powershell",
            reproduce_command,
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def write_case_report(
    result: FinalCaseResult,
    artifact_dir: Path,
    *,
    reproduce_command: str,
) -> Path:
    markdown = render_case_markdown(
        result,
        reproduce_command=reproduce_command,
    )
    return ArtifactWriter(artifact_dir).write_text("evaluation.md", markdown)


def render_run_markdown(summary: RunSummary, *, reproduce_command: str) -> str:
    lines = [
        f"# Evaluation run: {summary.status.value.upper()}",
        "",
        f"- Run: `{summary.run_id}`",
        f"- Suite: `{summary.suite}`",
        f"- Cases: `{len(summary.cases)}`",
        "",
        "## Difficulty coverage",
        "",
    ]
    for difficulty, count in sorted(
        summary.difficulty_counts.items(),
        key=lambda item: item[0].value,
    ):
        lines.append(f"- `{difficulty.value}`: {count}")
    lines.extend(["", "## Harness health", ""])
    for key, value in sorted(summary.harness_health.items()):
        lines.append(f"- `{key}`: `{json.dumps(value, sort_keys=True)}`")
    lines.extend(
        [
            "",
            "## Reproduce",
            "",
            "```powershell",
            reproduce_command,
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def write_run_report(
    summary: RunSummary,
    artifact_dir: Path,
    *,
    reproduce_command: str,
) -> tuple[Path, Path]:
    writer = ArtifactWriter(artifact_dir)
    summary_path = writer.write_json("summary.json", summary)
    markdown_path = writer.write_text(
        "evaluation.md",
        render_run_markdown(summary, reproduce_command=reproduce_command),
    )
    return summary_path, markdown_path
