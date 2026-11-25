"""Each judge prompt file must have the sections the calibration step relies on."""

from __future__ import annotations

from pathlib import Path

import pytest

JUDGES_DIR = Path(__file__).resolve().parents[1] / "judges"
JUDGE_FILES = [
    "groundedness.md",
    "answer_relevance.md",
    "no_causal_overclaim.md",
    "no_unrequested_verdict.md",
    "no_fabrication_after_failure.md",
    "scope_adherence.md",
]
REQUIRED_SECTIONS = ["## Criterion", "## Ignore", "## Examples", "## Output"]


@pytest.mark.parametrize("name", JUDGE_FILES)
def test_judge_file_has_required_sections(name: str) -> None:
    text = (JUDGES_DIR / name).read_text(encoding="utf-8")
    for section in REQUIRED_SECTIONS:
        assert section in text, f"{name} is missing {section}"


@pytest.mark.parametrize("name", JUDGE_FILES)
def test_judge_sections_appear_once(name: str) -> None:
    text = (JUDGES_DIR / name).read_text(encoding="utf-8")
    for section in REQUIRED_SECTIONS:
        assert text.count(section) == 1, f"{name} repeats {section}"


@pytest.mark.parametrize("name", JUDGE_FILES)
def test_judge_output_is_categorical_with_unknown(name: str) -> None:
    text = (JUDGES_DIR / name).read_text(encoding="utf-8")
    for verdict in ("`true`", "`false`", "`unknown`"):
        assert verdict in text, f"{name} must allow {verdict}"
