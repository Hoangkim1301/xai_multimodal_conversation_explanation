from __future__ import annotations

from pathlib import Path

import pytest

from simxai_eval.cli import main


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


def test_service_run_label_rejects_path_traversal(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main(
        ["run", "--suite", "smoke", "--service-run-label", "../escape", "--dry-run"]
    )

    assert exit_code == 2
    assert "service-run-label" in capsys.readouterr().err


def test_report_requires_explicit_run_id(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as error:
        main(["report"])

    assert error.value.code == 2
