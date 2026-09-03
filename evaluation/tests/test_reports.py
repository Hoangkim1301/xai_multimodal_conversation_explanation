from pathlib import Path

from simxai_eval.contracts import CaseStatus, RunSummary
from simxai_eval.reports import render_case_markdown, write_case_report, write_run_report
from simxai_eval.scoring.aggregate import aggregate_case

from test_aggregate import deterministic_score, semantic_score


def test_case_report_starts_with_verdict_and_links_evidence(tmp_path: Path) -> None:
    result = aggregate_case(
        deterministic=deterministic_score(60, ["cross_thread_leakage"]),
        semantic=[semantic_score("codex", 30)],
        critical=True,
        scenario_id="isolation-001",
    )

    markdown = render_case_markdown(
        result,
        reproduce_command="simxai-eval run --case isolation-001",
    )

    assert markdown.startswith("# Evaluation verdict: FAILED")
    assert "cross_thread_leakage" in markdown
    assert "trace.jsonl#0" in markdown
    assert "simxai-eval run --case isolation-001" in markdown
    assert "codex" in markdown

    path = write_case_report(
        result,
        tmp_path,
        reproduce_command="simxai-eval run --case isolation-001",
    )
    assert path.name == "evaluation.md"
    assert path.read_text(encoding="utf-8") == markdown


def test_run_report_writes_only_markdown(tmp_path: Path) -> None:
    summary = RunSummary(
        schema_version=1,
        run_id="run-1",
        suite="smoke",
        status=CaseStatus.SKIPPED,
        cases=[],
    )

    path = write_run_report(
        summary,
        tmp_path,
        reproduce_command="simxai-eval report --run-id run-1",
    )

    assert path.name == "evaluation.md"
    assert path.is_file()
    assert not (tmp_path / "summary.json").exists()
