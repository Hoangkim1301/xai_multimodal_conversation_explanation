from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

import pytest
import simxai_eval.cli as cli
from simxai_eval.artifacts import ArtifactWriter, sha256_path
from simxai_eval.cli import main
from simxai_eval.contracts import (
    ArtifactReference,
    CaseArtifact,
    CaseStatus,
    RunIndex,
    RunIndexEntry,
    RuntimeSummary,
    TraceEvent,
    UserTurn,
)


def test_find_repository_root_uses_checkout_for_installed_package(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    package_file = (
        tmp_path / "venv" / "lib" / "python3.11" / "site-packages" / "simxai_eval" / "cli.py"
    )
    package_file.parent.mkdir(parents=True)
    (tmp_path / "evaluation" / "scenarios").mkdir(parents=True)
    monkeypatch.setattr(cli, "__file__", str(package_file))
    monkeypatch.chdir(tmp_path)

    assert cli._find_repository_root() == tmp_path


def test_run_dry_run_lists_cases_without_contacting_services(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main(["run", "--suite", "smoke", "--dry-run"])

    assert exit_code == 0
    output = capsys.readouterr().out
    assert "20 scenarios" in output
    assert "basic=4" in output
    assert "adversarial=3" in output


def test_validate_reports_complete_suite(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(["validate", "--suite", "smoke"])

    assert exit_code == 0
    assert "20 valid scenarios" in capsys.readouterr().out


def test_report_requires_explicit_run_id(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as error:
        main(["report"])

    assert error.value.code == 2


def test_run_parser_exposes_explicit_debug_mode() -> None:
    args = cli.build_parser().parse_args(["run", "--suite", "smoke", "--debug"])

    assert args.debug is True


def test_read_run_index_rejects_legacy_schema_version(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli, "RESULTS_ROOT", tmp_path)
    run_id = "run-v1"
    run_root = tmp_path / "runs" / run_id
    run_root.mkdir(parents=True)
    (run_root / "run-index.json").write_text(
        '{"schema_version":1,"run_id":"run-v1","suite":"smoke","cases":[]}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Unsupported run index schema version 1"):
        cli._read_run_index(run_id)


def _write_replayable_run(root: Path, run_id: str) -> Path:
    run_root = root / "runs" / run_id
    case_dir = run_root / "cases" / "case-1" / "basic-tabular-prediction-001" / "1"
    writer = ArtifactWriter(case_dir)
    trace_path = writer.write_jsonl(
        "trace.jsonl",
        [
            TraceEvent(
                sequence=1,
                kind="user_message",
                payload={"text": "Predict this", "attachments": []},
            ),
            TraceEvent(
                sequence=2,
                kind="turn_complete",
                elapsed_ms=1,
                payload={"status": "completed"},
            ),
        ],
    )
    case = CaseArtifact(
        case_run_id="case-1",
        scenario_id="basic-tabular-prediction-001",
        repetition=1,
        status=CaseStatus.COMPLETED,
        started_at="2026-08-10T10:00:00Z",
        completed_at="2026-08-10T10:00:01Z",
        scenario_snapshot={"id": "basic-tabular-prediction-001"},
        public_inputs=[UserTurn(text="Predict this")],
        runtime=RuntimeSummary(duration_ms=1, turns_completed=1),
        trace=ArtifactReference(
            path="trace.jsonl",
            sha256=sha256_path(trace_path),
            size_bytes=trace_path.stat().st_size,
            media_type="application/jsonl",
        ),
    )
    writer.write_json("case.json", case)
    ArtifactWriter(run_root).write_json(
        "run-index.json",
        RunIndex(
            run_id=run_id,
            suite="smoke",
            evaluator="none",
            cases=[
                RunIndexEntry(
                    case_run_id="case-1",
                    scenario_id=case.scenario_id,
                    repetition=1,
                    status=CaseStatus.COMPLETED,
                    artifact_dir="cases/case-1/basic-tabular-prediction-001/1",
                    case_path="cases/case-1/basic-tabular-prediction-001/1/case.json",
                )
            ],
        ),
    )
    return case_dir


def test_score_replays_persisted_trace_and_updates_case_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_id = "run-replay"
    monkeypatch.setattr(cli, "RESULTS_ROOT", tmp_path)
    case_dir = _write_replayable_run(tmp_path, run_id)

    assert cli._score_command(Namespace(run_id=run_id, evaluator="none")) == 0

    case = json.loads((case_dir / "case.json").read_text(encoding="utf-8"))
    assert case["deterministic"] is not None
    assert case["verdict"] is not None
    assert not (case_dir / "deterministic-score.json").exists()
    assert (tmp_path / "runs" / run_id / "score-summary.json").is_file()


def test_score_rejects_tampered_canonical_trace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_id = "run-tampered"
    monkeypatch.setattr(cli, "RESULTS_ROOT", tmp_path)
    case_dir = _write_replayable_run(tmp_path, run_id)
    with (case_dir / "trace.jsonl").open("a", encoding="utf-8") as stream:
        stream.write("\n")

    with pytest.raises(ValueError, match="Canonical trace hash mismatch"):
        cli._score_command(Namespace(run_id=run_id, evaluator="none"))


def test_report_writes_human_review_with_question_and_expectation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_id = "run-human"
    monkeypatch.setattr(cli, "RESULTS_ROOT", tmp_path)
    _write_replayable_run(tmp_path, run_id)
    cli._score_command(Namespace(run_id=run_id, evaluator="none"))

    assert cli._report_command(Namespace(run_id=run_id)) == 0

    review = (tmp_path / "runs" / run_id / "human-review.md").read_text(encoding="utf-8")
    assert review.startswith("# Human review: run-human")
    assert "basic-tabular-prediction-001" in review
    assert "**Question**" in review
    assert "**Expected**" in review
    assert "**Generated answer**" in review
