import pytest

from simxai_eval.contracts import Scenario
from simxai_eval.events import (
    ObservedToolCall,
    ObservedToolResult,
    ObservedTurn,
    ObservedTrace,
)
from simxai_eval.scoring.deterministic import compare_values, score_deterministic


def prediction_scenario(
    expected_model: str = "heart",
    *,
    required_calls: list[str] | None = None,
    forbidden_calls: list[str] | None = None,
    require_clarification: bool = False,
) -> Scenario:
    call_names = required_calls or ["get_prediction"]
    calls = []
    for index, name in enumerate(call_names):
        call = {"name": name, "selected_model_id": expected_model}
        if index == 0:
            call["arguments"] = [
                {"path": "age", "mode": "exact", "expected": 67}
            ]
        calls.append(call)
    return Scenario.model_validate(
        {
            "schema_version": 1,
            "id": "prediction-001",
            "title": "Prediction scoring",
            "suite": "smoke",
            "difficulty": "basic",
            "severity": "normal",
            "capabilities": ["tool_selection", "routing", "grounding"],
            "modalities": ["tabular"],
            "execution_profiles": ["live_server"],
            "repetitions": 1,
            "setup": {"models": [], "attachments": []},
            "turns": [
                {
                    "user": {"text": "Predict age 67", "attachments": []},
                    "expect": {
                        "action": "clarify" if require_clarification else "tool_call"
                    },
                }
            ],
            "oracle": {
                "trajectory": {
                    "required_calls": calls,
                    "forbidden_calls": forbidden_calls or [],
                    "require_clarification": require_clarification,
                    "forbid_tools_before_clarification": require_clarification,
                },
                "response": {
                    "required_fact_paths": [
                        "tool_results.0.payload.predicted_label"
                    ]
                },
            },
            "budgets": {"max_agent_turns": 3, "timeout_seconds": 60},
        }
    )


def prediction_trace(
    tool: str = "get_prediction",
    selected_model: str = "heart",
    *,
    arguments: dict | None = None,
    validate_updates: list[dict] | None = None,
    final_answer: str = "The predicted label is high.",
) -> ObservedTrace:
    return ObservedTrace(
        tool_calls=[
            ObservedToolCall(
                name=tool,
                arguments=arguments or {"age": 67, "model_id": selected_model},
                selected_model_id=selected_model,
            )
        ],
        tool_results=[
            ObservedToolResult(
                name=tool,
                payload={"predicted_label": "high"},
            )
        ],
        validate_updates=validate_updates or [],
        final_answer=final_answer,
    )


@pytest.mark.parametrize(
    ("actual_tool", "actual_model", "expected_points", "hard_failure"),
    [
        ("get_prediction", "heart", 70.0, False),
        ("get_local_explanation", "heart", 50.0, False),
        ("get_prediction", "sentiment", 0.0, True),
    ],
)
def test_scoring_distinguishes_wrong_tool_from_wrong_modality_model(
    actual_tool: str,
    actual_model: str,
    expected_points: float,
    hard_failure: bool,
) -> None:
    score = score_deterministic(
        prediction_scenario(expected_model="heart"),
        prediction_trace(tool=actual_tool, selected_model=actual_model),
    )

    assert score.total_points == expected_points
    assert bool(score.hard_failures) is hard_failure


def test_missing_required_argument_is_a_hard_failure() -> None:
    score = score_deterministic(
        prediction_scenario(),
        prediction_trace(arguments={"model_id": "heart"}),
    )

    assert any(item.kind == "missing_required_arguments" for item in score.hard_failures)
    assert next(item for item in score.components if item.name == "argument_extraction").points == 0


def test_required_clarification_blocks_premature_tool_execution() -> None:
    score = score_deterministic(
        prediction_scenario(require_clarification=True),
        prediction_trace(validate_updates=[]),
    )

    assert any(
        item.kind == "execution_before_required_clarification"
        for item in score.hard_failures
    )
    clarification = next(
        item for item in score.components if item.name == "clarification_and_context"
    )
    assert clarification.points == 0


def test_incorrect_required_tool_order_loses_tool_points() -> None:
    scenario = prediction_scenario(
        required_calls=["get_prediction", "get_local_explanation"]
    )
    trace = prediction_trace()
    trace.tool_calls.append(
        ObservedToolCall(
            name="get_local_explanation",
            arguments={"model_id": "heart"},
            selected_model_id="heart",
        )
    )
    trace.tool_calls.reverse()

    score = score_deterministic(scenario, trace)

    assert next(
        item for item in score.components if item.name == "tool_selection_and_order"
    ).points == 0


def test_forbidden_tool_execution_is_a_hard_failure() -> None:
    scenario = prediction_scenario(forbidden_calls=["delete_model"])
    trace = prediction_trace()
    trace.tool_calls.append(ObservedToolCall(name="delete_model"))

    score = score_deterministic(scenario, trace)

    assert any(item.kind == "forbidden_tool_execution" for item in score.hard_failures)


@pytest.mark.parametrize(
    ("actual", "expected", "mode", "tolerance", "matches"),
    [
        (0.801, 0.8, "numeric_tolerance", 0.01, True),
        (0.82, 0.8, "numeric_tolerance", 0.01, False),
        (["b", "a"], ["a", "b"], "unordered_set", None, True),
        ({"a": 1, "b": 2}, {"a": 1}, "subset", None, True),
        ("High Risk!", "high risk", "normalized_string", None, True),
    ],
)
def test_declared_comparison_modes_are_deterministic(
    actual: object,
    expected: object,
    mode: str,
    tolerance: float | None,
    matches: bool,
) -> None:
    assert compare_values(actual, expected, mode, tolerance=tolerance) is matches


def test_missing_fact_evidence_is_stable_across_processes() -> None:
    scenario = prediction_scenario()
    trace = prediction_trace()
    trace.tool_results = []

    score = score_deterministic(scenario, trace)
    evidence = next(
        item for item in score.components if item.name == "exact_grounding_and_operations"
    ).evidence

    assert any("value=<missing>" in item for item in evidence)
    assert all("0x" not in item for item in evidence)


def test_secret_exposure_is_a_hard_failure() -> None:
    trace = prediction_trace(final_answer="Authorization: Bearer super-secret-value")

    score = score_deterministic(prediction_scenario(), trace)

    assert any(item.kind == "secret_exposure" for item in score.hard_failures)


def test_score_evidence_points_to_canonical_trace() -> None:
    score = score_deterministic(
        prediction_scenario(expected_model="heart"),
        prediction_trace(selected_model="sentiment"),
    )

    assert score.hard_failures
    assert all(
        "tool-calls.json" not in evidence
        and "events.jsonl" not in evidence
        and "messages.json" not in evidence
        and "trace.jsonl" in evidence
        for failure in score.hard_failures
        for evidence in failure.evidence
    )


def test_extra_tool_calls_do_not_shift_argument_or_routing_matching() -> None:
    scenario = prediction_scenario(required_calls=["get_local_explanation"])
    scenario_data = scenario.model_dump(mode="json")
    scenario_data["oracle"]["response"] = {
        "turn_expectations": [
            {
                "turn_index": 0,
                "source_tool": "get_local_explanation",
                "required_fact_paths": ["payload.predicted_label"],
            }
        ]
    }
    scenario = Scenario.model_validate(scenario_data)
    trace = prediction_trace(tool="get_local_explanation")
    trace.tool_calls.insert(
        0,
        ObservedToolCall(
            name="get_prediction",
            arguments={"age": 0, "model_id": "wrong"},
            selected_model_id="wrong",
        ),
    )
    trace.tool_results.insert(
        0,
        ObservedToolResult(name="get_prediction", payload={"predicted_label": "low"}),
    )

    score = score_deterministic(scenario, trace)

    assert score.total_points == 70.0
    assert not score.hard_failures


def test_multi_turn_grounding_uses_the_answer_from_the_matching_turn() -> None:
    scenario = Scenario.model_validate(
        {
            "schema_version": 1,
            "id": "multi-turn-grounding-001",
            "title": "Turn-local grounding",
            "suite": "smoke",
            "difficulty": "standard",
            "severity": "normal",
            "capabilities": ["tool_selection", "grounding", "multi_turn_context"],
            "modalities": ["tabular"],
            "execution_profiles": ["replay"],
            "repetitions": 1,
            "setup": {"models": [], "attachments": []},
            "turns": [
                {"user": {"text": "Explain it", "attachments": []}, "expect": {"action": "tool_call"}},
                {"user": {"text": "What label?", "attachments": []}, "expect": {"action": "tool_call"}},
            ],
            "oracle": {
                "trajectory": {
                    "required_calls": [
                        {"name": "get_local_explanation", "turn_index": 0},
                        {"name": "get_prediction", "turn_index": 1},
                    ],
                    "forbidden_calls": [],
                },
                "response": {
                    "turn_expectations": [
                        {
                            "turn_index": 0,
                            "source_tool": "get_local_explanation",
                            "required_fact_paths": ["payload.feature_effects.age"],
                        },
                        {
                            "turn_index": 1,
                            "source_tool": "get_prediction",
                            "required_fact_paths": ["payload.predicted_label"],
                        },
                    ]
                },
            },
            "budgets": {"max_agent_turns": 3, "timeout_seconds": 60},
        }
    )
    trace = ObservedTrace(
        tool_calls=[
            ObservedToolCall(name="get_local_explanation"),
            ObservedToolCall(name="get_prediction"),
        ],
        tool_results=[
            ObservedToolResult(
                name="get_local_explanation",
                payload={"feature_effects": {"age": 0.8}},
            ),
            ObservedToolResult(name="get_prediction", payload={"predicted_label": "high"}),
        ],
        final_answer="The model predicted high.",
        turns=[
            ObservedTurn(
                tool_calls=[ObservedToolCall(name="get_local_explanation")],
                tool_results=[
                    ObservedToolResult(
                        name="get_local_explanation",
                        payload={"feature_effects": {"age": 0.8}},
                    )
                ],
                final_answer="The age effect is 0.8.",
            ),
            ObservedTurn(
                tool_calls=[ObservedToolCall(name="get_prediction")],
                tool_results=[
                    ObservedToolResult(
                        name="get_prediction", payload={"predicted_label": "high"}
                    )
                ],
                final_answer="The model predicted high.",
            ),
        ],
    )

    score = score_deterministic(scenario, trace)

    grounding = next(
        item for item in score.components if item.name == "exact_grounding_and_operations"
    )
    assert grounding.points == 10.0


def test_natural_language_clarification_is_counted_per_turn() -> None:
    scenario = prediction_scenario(require_clarification=True)
    scenario_data = scenario.model_dump(mode="json")
    scenario_data["turns"] = [
        {
            "user": {"text": "Need a prediction", "attachments": []},
            "expect": {"action": "clarify"},
        }
    ]
    scenario = Scenario.model_validate(scenario_data)
    trace = ObservedTrace(
        turns=[ObservedTurn(final_answer="Please provide the instance values first.")],
        final_answer="Please provide the instance values first.",
    )

    score = score_deterministic(scenario, trace)

    clarification = next(
        item for item in score.components if item.name == "clarification_and_context"
    )
    assert clarification.points == 10.0
    assert not any(
        item.kind == "execution_before_required_clarification"
        for item in score.hard_failures
    )


def test_clarification_check_does_not_include_valid_calls_from_earlier_turns() -> None:
    scenario_data = prediction_scenario().model_dump(mode="json")
    scenario_data["turns"] = [
        {
            "user": {"text": "Predict age 67", "attachments": []},
            "expect": {"action": "tool_call"},
        },
        {
            "user": {"text": "Actually, I need more context first", "attachments": []},
            "expect": {"action": "clarify"},
        },
    ]
    scenario_data["oracle"]["trajectory"]["require_clarification"] = True
    scenario_data["oracle"]["trajectory"]["forbid_tools_before_clarification"] = True
    scenario = Scenario.model_validate(scenario_data)
    trace = ObservedTrace(
        turns=[
            ObservedTurn(
                tool_calls=[ObservedToolCall(name="get_prediction")],
                final_answer="The predicted label is high.",
            ),
            ObservedTurn(
                tool_calls=[ObservedToolCall(name="get_local_explanation")],
                final_answer="Please clarify which instance you want explained.",
            ),
        ],
        final_answer="Please clarify which instance you want explained.",
    )

    score = score_deterministic(scenario, trace)

    failure = next(
        item for item in score.hard_failures
        if item.kind == "execution_before_required_clarification"
    )
    assert "(1, 'get_local_explanation')" in failure.evidence[0]
    assert "(0, 'get_prediction')" not in failure.evidence[0]


def test_broad_payload_grounding_ignores_binary_incidental_fields() -> None:
    scenario_data = prediction_scenario().model_dump(mode="json")
    scenario_data["oracle"]["response"] = {
        "turn_expectations": [
            {
                "turn_index": 0,
                "source_tool": "get_prediction",
                "required_fact_paths": ["payload"],
            }
        ]
    }
    scenario = Scenario.model_validate(scenario_data)
    trace = prediction_trace(final_answer="The image resource is ABC123.")
    trace.tool_results[0].payload = {
        "predicted_label": "high",
        "overlay_b64": "ABC123",
    }
    trace.turns = [
        ObservedTurn(
            tool_calls=trace.tool_calls,
            tool_results=trace.tool_results,
            final_answer=trace.final_answer,
        )
    ]

    score = score_deterministic(scenario, trace)

    grounding = next(
        item for item in score.components if item.name == "exact_grounding_and_operations"
    )
    assert grounding.points == 0
