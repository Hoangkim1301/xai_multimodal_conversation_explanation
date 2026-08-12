"""Unit tests for evaluation/eval_parsing.py."""

from evaluation.eval_parsing import build_parsing_accuracy_report, format_report_text
from evaluation.metrics import score_case, score_turn


def _case(case_id, level, turns):
    return score_case(case_id, level, turns)


def test_report_classifies_wrong_tool_failure():
    turn = score_turn(
        turn_index=0,
        user_message="why",
        expected_tool="get_local_explanation",
        ground_truth_args={"instance": {"a": 1}},
        actual_tool="get_prediction",
        actual_args={"instance": {"a": 1}},
    )
    report = build_parsing_accuracy_report([_case("c1", "single_turn", [turn])])

    assert report["n_failures"] == 1
    assert report["failures"][0]["reason"] == "wrong_tool"
    assert report["failures"][0]["case_id"] == "c1"


def test_report_classifies_missing_args_failure():
    turn = score_turn(
        turn_index=0,
        user_message="flip",
        expected_tool="explain_how_to_be_that",
        ground_truth_args={"instance": {"a": 1}, "target_label": "spam"},
        actual_tool="explain_how_to_be_that",
        actual_args={"instance": {"a": 1}},
    )
    report = build_parsing_accuracy_report([_case("c1", "single_turn", [turn])])

    assert report["failures"][0]["reason"] == "wrong_args"
    assert "target_label" in report["failures"][0]["detail"]


def test_report_classifies_expected_tool_but_none_called():
    turn = score_turn(
        turn_index=0,
        user_message="predict",
        expected_tool="get_prediction",
        ground_truth_args={"instance": {}},
        actual_tool=None,
        actual_args=None,
    )
    report = build_parsing_accuracy_report([_case("c1", "single_turn", [turn])])

    assert report["failures"][0]["reason"] == "expected_tool_but_none_called"


def test_report_classifies_unexpected_tool_call():
    turn = score_turn(
        turn_index=0,
        user_message="hi",
        expected_tool=None,
        ground_truth_args=None,
        actual_tool="get_prediction",
        actual_args={},
    )
    report = build_parsing_accuracy_report([_case("c1", "single_turn", [turn])])

    assert report["failures"][0]["reason"] == "expected_no_tool_but_called_one"


def test_report_classifies_missed_clarification():
    turn = score_turn(
        turn_index=0,
        user_message="predict?",
        expected_tool=None,
        ground_truth_args=None,
        actual_tool=None,
        actual_args=None,
        expect_clarification=True,
        got_clarification=False,
    )
    report = build_parsing_accuracy_report([_case("c1", "single_turn", [turn])])

    assert report["failures"][0]["reason"] == "missed_clarification"


def test_report_no_failures_when_all_correct():
    turn = score_turn(
        turn_index=0,
        user_message="predict",
        expected_tool="get_prediction",
        ground_truth_args={"instance": {}},
        actual_tool="get_prediction",
        actual_args={"instance": {}},
    )
    report = build_parsing_accuracy_report([_case("c1", "single_turn", [turn])])

    assert report["n_failures"] == 0
    assert report["failures"] == []


def test_targets_met_flags_pass_and_fail():
    correct_turn = score_turn(
        turn_index=0,
        user_message="predict",
        expected_tool="get_prediction",
        ground_truth_args={"instance": {}},
        actual_tool="get_prediction",
        actual_args={"instance": {}},
    )
    report = build_parsing_accuracy_report([_case("c1", "single_turn", [correct_turn])])

    assert report["targets"]["single_turn_accuracy"]["met"] is True
    # No multi_turn cases at all -> 0.0 actual, which is below the 0.88 target.
    assert report["targets"]["multi_turn_accuracy"]["met"] is False
    assert report["all_targets_met"] is False


def test_format_report_text_includes_pass_fail_markers():
    correct_turn = score_turn(
        turn_index=0,
        user_message="predict",
        expected_tool="get_prediction",
        ground_truth_args={"instance": {}},
        actual_tool="get_prediction",
        actual_args={"instance": {}},
    )
    report = build_parsing_accuracy_report([_case("c1", "single_turn", [correct_turn])])
    text = format_report_text(report)

    assert "PASS" in text or "FAIL" in text
    assert "single_turn_accuracy" in text
