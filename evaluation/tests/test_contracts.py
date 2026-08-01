from pydantic import ValidationError
import pytest

from simxai_eval.contracts import Difficulty, Scenario, SemanticEvaluation


def test_scenario_requires_balanced_metadata_and_oracle() -> None:
    scenario = Scenario.model_validate(
        {
            "schema_version": 1,
            "id": "tabular-prediction-001",
            "title": "Direct tabular prediction",
            "suite": "smoke",
            "difficulty": "basic",
            "severity": "normal",
            "capabilities": ["intent_selection", "argument_extraction"],
            "modalities": ["tabular"],
            "execution_profiles": ["live_server"],
            "repetitions": 1,
            "setup": {"models": [], "attachments": []},
            "turns": [
                {
                    "user": {"text": "Predict this row"},
                    "expect": {"action": "tool_call"},
                }
            ],
            "oracle": {
                "trajectory": {"required_calls": [], "forbidden_calls": []}
            },
            "budgets": {"max_agent_turns": 3, "timeout_seconds": 60},
        }
    )

    assert scenario.difficulty is Difficulty.BASIC


def test_scenario_rejects_unknown_authored_fields() -> None:
    with pytest.raises(ValidationError):
        Scenario.model_validate(
            {
                "schema_version": 1,
                "id": "bad-case",
                "unexpected": "must not be silently accepted",
            }
        )


def test_semantic_evaluation_rejects_points_above_thirty() -> None:
    with pytest.raises(ValidationError):
        SemanticEvaluation(
            evaluator_id="judge",
            status="completed",
            faithful_synthesis_points=31,
            contextual_coherence_points=0,
            clarity_points=0,
            deductions=[],
        )
