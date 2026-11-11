"""Pure verdict and pass^k logic: a missing or unknown score is never a pass."""

from __future__ import annotations

from langfuse_eval.report import normalize_verdict, pass_by_item, pass_pow_k


def test_all_hard_scores_true_is_pass() -> None:
    scores = {"item-1": {"model_correct": True, "within_budget": True}}
    assert pass_by_item(scores, ["model_correct", "within_budget"]) == {"item-1": True}


def test_any_hard_score_false_is_fail() -> None:
    scores = {"item-1": {"model_correct": True, "within_budget": False}}
    assert pass_by_item(scores, ["model_correct", "within_budget"]) == {"item-1": False}


def test_missing_score_is_not_a_pass() -> None:
    scores = {"item-1": {"model_correct": True}}
    assert pass_by_item(scores, ["model_correct", "within_budget"]) == {"item-1": None}


def test_identical_questions_stay_separate() -> None:
    scores = {"item-a": {"model_correct": True}, "item-b": {"model_correct": False}}
    assert pass_by_item(scores, ["model_correct"]) == {"item-a": True, "item-b": False}


def test_string_verdicts_are_normalized() -> None:
    assert normalize_verdict("true") is True
    assert normalize_verdict("false") is False
    assert normalize_verdict("unknown") is None
    assert normalize_verdict("False") is False


def test_numeric_boolean_scores() -> None:
    """Langfuse returns our boolean scores as NUMERIC 1 and 0."""
    assert normalize_verdict(1) is True
    assert normalize_verdict(0) is False
    assert normalize_verdict(1.0) is True
    assert normalize_verdict(0.0) is False
    assert normalize_verdict(0.5) is None


def test_string_false_is_not_a_pass_in_pass_by_item() -> None:
    scores = {"item-1": {"groundedness": "false"}}
    assert pass_by_item(scores, ["groundedness"]) == {"item-1": False}


def test_pass_pow_k_requires_every_run_to_pass() -> None:
    runs = [{"item-1": True}, {"item-1": True}, {"item-1": True}]
    assert pass_pow_k(runs) == {"item-1": "pass"}


def test_pass_pow_k_fails_when_any_run_fails() -> None:
    runs = [{"item-1": True}, {"item-1": False}, {"item-1": True}]
    assert pass_pow_k(runs) == {"item-1": "fail"}


def test_pass_pow_k_reports_missing_when_no_run_failed() -> None:
    runs = [{"item-1": True}, {"item-1": None}]
    assert pass_pow_k(runs) == {"item-1": "missing"}


def test_report_warns_on_rubric_change(tmp_path) -> None:
    from langfuse_eval.report import rubric_change_warnings, rubric_hashes

    (tmp_path / "groundedness.md").write_text("v1", encoding="utf-8")
    before = rubric_hashes(tmp_path)
    (tmp_path / "groundedness.md").write_text("v2", encoding="utf-8")
    warnings = rubric_change_warnings(before, rubric_hashes(tmp_path))
    assert warnings and "groundedness.md" in warnings[0]
