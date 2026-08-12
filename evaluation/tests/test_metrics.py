"""Unit tests for evaluation/metrics.py — pure logic, no live server."""

from evaluation.metrics import (
    build_parsing_report,
    score_case,
    score_turn,
)


def test_score_turn_exact_match_is_correct():
    result = score_turn(
        turn_index=0,
        user_message="predict",
        expected_tool="get_prediction",
        ground_truth_args={"instance": {"a": 1}},
        actual_tool="get_prediction",
        actual_args={"instance": {"a": 1}},
    )
    assert result.turn_correct
    assert result.tool_name_correct
    assert result.args_correct


def test_score_turn_numeric_string_tolerance():
    """148 vs "148" vs 148.0 should all be treated as equal, matching the
    backend's own coercion layer (prediction/inputs.py)."""
    result = score_turn(
        turn_index=0,
        user_message="predict",
        expected_tool="get_prediction",
        ground_truth_args={"instance": {"Glucose": 148}},
        actual_tool="get_prediction",
        actual_args={"instance": {"Glucose": "148"}},
    )
    assert result.args_correct


def test_score_turn_string_case_tolerance():
    result = score_turn(
        turn_index=0,
        user_message="flip",
        expected_tool="explain_how_to_be_that",
        ground_truth_args={"instance": {"x": 1}, "target_label": "Spam"},
        actual_tool="explain_how_to_be_that",
        actual_args={"instance": {"x": 1}, "target_label": " spam "},
    )
    assert result.args_correct


def test_score_turn_wrong_tool():
    result = score_turn(
        turn_index=0,
        user_message="why",
        expected_tool="get_local_explanation",
        ground_truth_args={"instance": {"a": 1}},
        actual_tool="get_prediction",
        actual_args={"instance": {"a": 1}},
    )
    assert not result.turn_correct
    assert not result.tool_name_correct
    assert result.args_correct is False


def test_score_turn_missing_key():
    result = score_turn(
        turn_index=0,
        user_message="flip",
        expected_tool="explain_how_to_be_that",
        ground_truth_args={"instance": {"a": 1}, "target_label": "spam"},
        actual_tool="explain_how_to_be_that",
        actual_args={"instance": {"a": 1}},
    )
    assert not result.turn_correct
    assert result.tool_name_correct
    assert result.args_correct is False
    assert "target_label" in result.arg_comparison.missing_keys


def test_score_turn_no_tool_expected_and_none_called():
    result = score_turn(
        turn_index=0,
        user_message="hi",
        expected_tool=None,
        ground_truth_args=None,
        actual_tool=None,
        actual_args=None,
    )
    assert result.turn_correct


def test_score_turn_no_tool_expected_but_one_called():
    result = score_turn(
        turn_index=0,
        user_message="hi",
        expected_tool=None,
        ground_truth_args=None,
        actual_tool="get_prediction",
        actual_args={},
    )
    assert not result.turn_correct


def test_score_turn_expects_clarification_and_gets_one():
    result = score_turn(
        turn_index=0,
        user_message="what does it predict?",
        expected_tool=None,
        ground_truth_args=None,
        actual_tool=None,
        actual_args=None,
        expect_clarification=True,
        got_clarification=True,
    )
    assert result.turn_correct


def test_score_turn_expects_clarification_but_didnt_get_one():
    result = score_turn(
        turn_index=0,
        user_message="what does it predict?",
        expected_tool=None,
        ground_truth_args=None,
        actual_tool=None,
        actual_args=None,
        expect_clarification=True,
        got_clarification=False,
    )
    assert not result.turn_correct


def test_parsing_report_single_and_multi_turn_split():
    single_turn_correct = score_turn(
        turn_index=0,
        user_message="a",
        expected_tool="get_prediction",
        ground_truth_args={"instance": {}},
        actual_tool="get_prediction",
        actual_args={"instance": {}},
    )
    multi_turn_wrong = score_turn(
        turn_index=1,
        user_message="b",
        expected_tool="get_local_explanation",
        ground_truth_args={"instance": {}},
        actual_tool="get_prediction",
        actual_args={"instance": {}},
    )

    single_case = score_case("s1", "single_turn", [single_turn_correct])
    multi_case = score_case(
        "m1",
        "multi_turn",
        [single_turn_correct, multi_turn_wrong],
    )

    report = build_parsing_report([single_case, multi_case])

    assert report.single_turn_accuracy() == 1.0
    assert report.multi_turn_accuracy() == 0.5
    # dialogue-level: s1 fully correct, m1 has one wrong turn -> 1/2 dialogues correct
    assert report.dialogue_level_accuracy() == 0.5


def test_parsing_report_empty():
    report = build_parsing_report([])
    summary = report.summary()
    assert summary["n_cases"] == 0
    assert summary["single_turn_accuracy"] == 0.0
