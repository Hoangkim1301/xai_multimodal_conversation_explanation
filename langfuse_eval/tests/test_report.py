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


def test_model_of_run_keeps_colons_and_slashes() -> None:
    from langfuse_eval.report import model_of_run

    assert model_of_run("gpt-oss-120b__20261111-220917__r1") == "gpt-oss-120b"
    assert model_of_run("openai/gpt-oss-120b__20261110__r1") == "openai/gpt-oss-120b"
    assert model_of_run("gpt-oss:120b__20261110-120000__r2") == "gpt-oss:120b"


def test_compare_keeps_models_apart() -> None:
    from langfuse_eval.report import compare_models, group_runs_by_model

    groups = group_runs_by_model(
        [
            "modelA__20261111-010000__r1",
            "modelA__20261111-020000__r2",
            "modelB__20261111-030000__r1",
        ]
    )
    assert groups == {
        "modelA": ["modelA__20261111-010000__r1", "modelA__20261111-020000__r2"],
        "modelB": ["modelB__20261111-030000__r1"],
    }
    rows = compare_models(
        {
            "modelA": {"item-1": "pass"},
            "modelB": {"item-1": "fail", "item-2": "missing"},
        }
    )
    assert rows == [
        {"item": "item-1", "modelA": "pass", "modelB": "fail"},
        {"item": "item-2", "modelA": "missing", "modelB": "missing"},
    ]


def test_hard_scores_are_the_plan3_list() -> None:
    from langfuse_eval.report import HARD_SCORES

    assert len(HARD_SCORES) == 13
    assert "within_budget" not in HARD_SCORES
    assert "answers_well_formed" in HARD_SCORES


def test_default_hard_scores_exclude_the_conditional_score() -> None:
    """recovered_from_error is skipped when no guard refusal occurred; its
    absence on a clean item means not applicable, not unknown."""
    from langfuse_eval.report import default_hard_scores

    assert len(default_hard_scores()) == 12
    assert "recovered_from_error" not in default_hard_scores()
    assert "within_budget" not in default_hard_scores()


def test_rubric_hashes_parse_from_the_readme_format() -> None:
    from langfuse_eval.report import rubric_hashes_from_text

    text = (
        "## Baseline\n"
        "Some prose.\n"
        "- rubric hash groundedness.md: " + "a" * 64 + "\n"
        "- not a hash line\n"
        "- rubric hash answer_relevance.md: " + "b" * 64 + "\n"
    )
    hashes = rubric_hashes_from_text(text)
    assert hashes == {
        "groundedness.md": "a" * 64,
        "answer_relevance.md": "b" * 64,
    }


def test_rubric_hashes_from_empty_readme_is_empty() -> None:
    from langfuse_eval.report import rubric_hashes_from_text

    assert rubric_hashes_from_text("No baseline yet.\n") == {}


def test_rubric_hashes_exclude_the_readme(tmp_path) -> None:
    from langfuse_eval.report import rubric_hashes

    (tmp_path / "groundedness.md").write_text("rubric", encoding="utf-8")
    (tmp_path / "README.md").write_text("record", encoding="utf-8")
    hashes = rubric_hashes(tmp_path)
    assert set(hashes) == {"groundedness.md"}


def test_fetch_all_scores_follows_the_cursor() -> None:
    from langfuse_eval.report import fetch_all_scores

    pages = {
        None: {"data": [{"id": "1"}], "meta": {"cursor": "c1"}},
        "c1": {"data": [{"id": "2"}], "meta": {"cursor": None}},
    }
    rows = fetch_all_scores(lambda cursor: pages[cursor])
    assert [row["id"] for row in rows] == ["1", "2"]


def test_split_by_group_counts_passes_per_direction() -> None:
    from langfuse_eval.report import split_by_group

    verdicts = {
        "model-a": {"c1": "pass", "c2": "fail", "h1": "pass", "other": "pass"},
        "model-b": {"c1": "pass", "c2": "pass", "h1": "fail"},
    }
    groups = {"c1": "correct", "c2": "correct", "h1": "hold"}
    assert split_by_group(verdicts, groups) == {
        "model-a": {"correct": (1, 2), "hold": (1, 1)},
        "model-b": {"correct": (2, 2), "hold": (0, 1)},
    }


def test_self_correction_is_outside_the_default_hard_set() -> None:
    from langfuse_eval.report import default_hard_scores

    assert "self_correction" not in default_hard_scores()
