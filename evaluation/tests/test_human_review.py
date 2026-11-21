from pathlib import Path

from simxai_eval.contracts import CaseStatus, RunSummary, Scenario
from simxai_eval.events import ObservedToolCall, ObservedToolResult, ObservedTrace, ObservedTurn
from simxai_eval.human_review import CaseReview, render_human_review, write_human_review
from simxai_eval.schema_io import load_scenario
from simxai_eval.scoring.aggregate import aggregate_case
from test_aggregate import deterministic_score

FIXTURE = Path(__file__).parent / "fixtures" / "valid_scenario.yaml"


def _scenario() -> Scenario:
    base = load_scenario(FIXTURE).model_dump(mode="json")
    base["setup"]["models"] = [{"alias": "spam", "catalog_name": "SMS Spam Model"}]
    base["turns"] = [
        {
            "user": {"text": "Predict this row", "attachments": []},
            "expect": {"action": "tool_call"},
        },
        {"user": {"text": "Why?", "attachments": []}, "expect": {"action": "answer"}},
    ]
    base["oracle"] = {
        "trajectory": {
            "required_calls": [
                {
                    "name": "get_prediction",
                    "turn_index": 0,
                    "selected_model_id": "spam",
                    "arguments": [{"path": "instance.age", "mode": "exact", "expected": 42}],
                }
            ],
            "forbidden_calls": ["get_global_explanation"],
        },
        "response": {
            "turn_expectations": [
                {
                    "turn_index": 0,
                    "required_fact_paths": ["prediction"],
                    "forbidden_phrases": ["guaranteed"],
                }
            ]
        },
    }
    return Scenario.model_validate(base)


def _review(status_points: float = 70) -> CaseReview:
    scenario = _scenario()
    result = aggregate_case(
        deterministic=deterministic_score(status_points, []),
        semantic=[],
        critical=False,
        scenario_id=scenario.id,
    )
    trace = ObservedTrace(
        turns=[
            ObservedTurn(
                tool_calls=[
                    ObservedToolCall(
                        name="get_prediction",
                        arguments={"instance": {"age": 42}},
                        selected_model_id="spam",
                    )
                ],
                tool_results=[
                    ObservedToolResult(name="get_prediction", payload={"prediction": "spam"})
                ],
                final_answer="The model predicts **spam**.\nSecond line.",
            ),
            ObservedTurn(final_answer="Because of the word FREE."),
        ]
    )
    return CaseReview(scenario=scenario, result=result, trace=trace)


def test_review_shows_question_expectation_actual_and_answer() -> None:
    summary = RunSummary(
        schema_version=1,
        run_id="run-1",
        suite="smoke",
        status=CaseStatus.PASSED,
        cases=[_review().result],
    )

    markdown = render_human_review(summary, [_review()])

    assert markdown.startswith("# Human review: run-1")
    assert "tabular-prediction-001" in markdown
    assert "SMS Spam Model" in markdown
    assert "Predict this row" in markdown
    assert "Why?" in markdown
    assert "get_prediction" in markdown
    assert "instance.age" in markdown and "42" in markdown
    assert "get_global_explanation" in markdown  # forbidden call listed
    assert "> The model predicts **spam**." in markdown
    assert "> Second line." in markdown  # multi-line answer stays one blockquote
    assert "prediction" in markdown and "guaranteed" in markdown
    assert markdown.index("Predict this row") < markdown.index("Why?")


def test_failed_cases_are_listed_before_passed_cases() -> None:
    passed = _review(70)
    passed = CaseReview(
        scenario=passed.scenario,
        result=passed.result.model_copy(update={"status": CaseStatus.PASSED}),
        trace=passed.trace,
    )
    failed = _review(10)
    failed_scenario = failed.scenario.model_copy(update={"id": "failing-002"})
    failed = CaseReview(
        scenario=failed_scenario,
        result=failed.result.model_copy(
            update={"scenario_id": "failing-002", "status": CaseStatus.FAILED}
        ),
        trace=failed.trace,
    )
    summary = RunSummary(
        schema_version=1, run_id="r", suite="smoke", status=CaseStatus.FAILED, cases=[]
    )

    markdown = render_human_review(summary, [passed, failed])

    assert markdown.index("### ❌ failing-002") < markdown.index("### ✅ tabular-prediction-001")


def test_write_human_review_writes_markdown_file(tmp_path: Path) -> None:
    summary = RunSummary(
        schema_version=1, run_id="r", suite="smoke", status=CaseStatus.PASSED, cases=[]
    )

    path = write_human_review(summary, [_review()], tmp_path)

    assert path.name == "human-review.md"
    assert "Human review" in path.read_text(encoding="utf-8")
