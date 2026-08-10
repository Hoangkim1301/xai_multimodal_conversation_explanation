from pydantic import ValidationError
import pytest

import simxai_eval.contracts as contracts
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


def test_trace_event_accepts_every_canonical_observable_kind() -> None:
    kinds = [
        "user_message",
        "agent_step",
        "tool_call",
        "tool_result",
        "assistant_message",
        "error",
        "turn_complete",
    ]

    trace_event = getattr(contracts, "TraceEvent", None)
    assert trace_event is not None
    events = [
        trace_event(sequence=index, kind=kind, payload={})
        for index, kind in enumerate(kinds, start=1)
    ]

    assert [event.kind for event in events] == kinds


def test_case_artifact_rejects_raw_langgraph_fields() -> None:
    payload = {
        "schema_version": 2,
        "case_run_id": "case-1",
        "scenario_id": "scenario-1",
        "repetition": 1,
        "status": "completed",
        "started_at": "2026-08-10T10:00:00Z",
        "completed_at": "2026-08-10T10:00:01Z",
        "thread_id": "thread-1",
        "scenario_snapshot": {"id": "scenario-1"},
        "public_inputs": [{"text": "Hello", "attachments": []}],
        "model_aliases": {"model": "runtime-model-id"},
        "runtime": {"duration_ms": 1, "turns_completed": 1},
        "failure": None,
        "trace": {
            "path": "trace.jsonl",
            "sha256": "a" * 64,
            "size_bytes": 10,
            "media_type": "application/jsonl",
        },
        "deterministic": None,
        "semantic_references": [],
        "verdict": None,
        "final_state": {"values": {}},
    }

    case_artifact = getattr(contracts, "CaseArtifact", None)
    assert case_artifact is not None
    with pytest.raises(ValidationError):
        case_artifact.model_validate(payload)


def test_run_index_is_reference_only() -> None:
    run_index = getattr(contracts, "RunIndex", None)
    assert run_index is not None
    index = run_index.model_validate(
        {
            "schema_version": 2,
            "run_id": "run-1",
            "suite": "smoke",
            "evaluator": "none",
            "cases": [
                {
                    "case_run_id": "case-1",
                    "scenario_id": "scenario-1",
                    "repetition": 1,
                    "status": "completed",
                    "artifact_dir": "cases/case-1/scenario-1/1",
                    "case_path": "cases/case-1/scenario-1/1/case.json",
                }
            ],
        }
    )

    assert index.cases[0].case_path.endswith("/case.json")
    serialized = index.model_dump(mode="json")
    assert set(serialized) == {
        "schema_version",
        "run_id",
        "suite",
        "evaluator",
        "profile",
        "debug",
        "created_at",
        "cases",
    }
    assert "observations" not in serialized
    assert "trace" not in serialized
