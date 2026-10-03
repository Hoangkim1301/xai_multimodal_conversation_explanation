import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from simxai_eval.api_client import TestOwnership
from simxai_eval.contracts import CaseStatus, ModelFixtureSpec, NormalizedEvent, Scenario, SetupSpec
from simxai_eval.events import ObservedToolCall, ObservedToolResult, ObservedTrace
from simxai_eval.langgraph_observer import (
    InfrastructureFailure,
    TurnObservation,
)
from simxai_eval.runner import _alias_trace_models, _resolve_model_setup, build_run_id, run_scenario


class RecordingObserver:
    def __init__(self, observation: TurnObservation | None = None) -> None:
        self.inputs: list[dict[str, Any]] = []
        self.observation = observation or TurnObservation(
            events=[],
            final_state={
                "values": {
                    "messages": [
                        {
                            "type": "ai",
                            "content": "I need the instance before I can explain it.",
                            "tool_calls": [],
                        }
                    ]
                }
            },
            history=[],
            duration_ms=1,
        )

    async def create_thread(self, metadata: dict[str, Any]) -> str:
        return "thread-1"

    async def run_turn(
        self,
        thread_id: str,
        text: str,
        timeout_seconds: float,
    ) -> TurnObservation:
        self.inputs.append({"messages": [{"role": "human", "content": text}]})
        return self.observation


class ExplodingObserver(RecordingObserver):
    async def run_turn(
        self,
        thread_id: str,
        text: str,
        timeout_seconds: float,
    ) -> TurnObservation:
        raise OSError("server disconnected")


class ToolCallObserver(RecordingObserver):
    def __init__(self) -> None:
        super().__init__()
        self.observation = TurnObservation(
            events=[],
            final_state={
                "values": {
                    "messages": [
                        {
                            "type": "ai",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call-1",
                                    "name": "get_prediction",
                                    "args": {"model_id": "heart"},
                                }
                            ],
                        }
                    ]
                }
            },
            history=[],
            duration_ms=1,
        )


class FakeApiClient:
    def __init__(self) -> None:
        self.cleanup_calls = 0

    async def list_models(self) -> list[dict[str, Any]]:
        return []

    @asynccontextmanager
    async def owned_setup(self, run_id: str):
        ownership = TestOwnership(run_id=run_id)
        try:
            yield ownership
        finally:
            self.cleanup_calls += 1


class CatalogApi(FakeApiClient):
    def __init__(self, catalog: list[dict[str, Any]]) -> None:
        super().__init__()
        self.catalog = catalog

    async def list_models(self) -> list[dict[str, Any]]:
        return self.catalog

    @asynccontextmanager
    async def owned_setup(self, run_id: str):
        ownership = TestOwnership(run_id=run_id)
        try:
            yield ownership
        finally:
            self.cleanup_calls += 1


def test_case_run_id_is_bounded_for_windows_paths() -> None:
    run_id = build_run_id("scenario-" + ("x" * 200), 1)

    assert run_id.startswith("case-")
    assert len(run_id) <= 40


def test_trace_model_ids_are_normalized_to_fixture_aliases() -> None:
    trace = ObservedTrace(
        tool_calls=[
            ObservedToolCall(
                name="get_prediction",
                arguments={"model_id": "uuid-heart", "instance": {"age": 52}},
                selected_model_id="uuid-heart",
            )
        ],
        tool_results=[
            ObservedToolResult(
                name="get_prediction",
                payload={"model_id": "uuid-heart", "predicted_label": "low"},
            )
        ],
    )

    normalized = _alias_trace_models(trace, {"heart-risk": "uuid-heart"})

    assert normalized.tool_calls[0].selected_model_id == "heart-risk"
    assert normalized.tool_calls[0].arguments["model_id"] == "heart-risk"
    assert normalized.tool_results[0].payload["model_id"] == "heart-risk"
    assert trace.tool_calls[0].selected_model_id == "uuid-heart"


@pytest.mark.asyncio
async def test_model_setup_resolves_existing_catalog_name_without_uploading() -> None:
    scenario = make_scenario().model_copy(
        update={
            "setup": SetupSpec(
                models=[ModelFixtureSpec(alias="heart-risk", catalog_name="Heart Risk")]
            )
        }
    )
    api = CatalogApi([{"model_id": "model-1", "name": "Heart Risk"}])

    assert await _resolve_model_setup(scenario, api) == {"heart-risk": "model-1"}


@pytest.mark.asyncio
async def test_model_setup_rejects_missing_or_ambiguous_catalog_names() -> None:
    scenario = make_scenario().model_copy(
        update={
            "setup": SetupSpec(
                models=[ModelFixtureSpec(alias="heart-risk", catalog_name="Heart Risk")]
            )
        }
    )

    with pytest.raises(ValueError, match="missing"):
        await _resolve_model_setup(scenario, CatalogApi([]))
    with pytest.raises(ValueError, match="ambiguous"):
        await _resolve_model_setup(
            scenario,
            CatalogApi(
                [
                    {"model_id": "model-1", "name": "Heart Risk"},
                    {"model_id": "model-2", "name": "Heart Risk"},
                ]
            ),
        )


def make_scenario(
    *,
    user_text: str = "Why this result?",
    forbidden_claim_types: list[str] | None = None,
    required_tool: str = "get_local_explanation",
) -> Scenario:
    return Scenario.model_validate(
        {
            "schema_version": 1,
            "id": "gold-isolation-001",
            "title": "Gold isolation",
            "suite": "smoke",
            "difficulty": "standard",
            "severity": "normal",
            "capabilities": ["grounding"],
            "modalities": ["tabular"],
            "execution_profiles": ["live_server"],
            "repetitions": 1,
            "setup": {"models": [], "attachments": []},
            "turns": [
                {
                    "user": {"text": user_text, "attachments": []},
                    "expect": {"action": "clarify"},
                }
            ],
            "oracle": {
                "trajectory": {
                    "required_calls": [{"name": required_tool}],
                    "forbidden_calls": [],
                },
                "response": {
                    "forbidden_claim_types": forbidden_claim_types or [],
                },
            },
            "budgets": {"max_agent_turns": 3, "timeout_seconds": 10},
        }
    )


@pytest.mark.asyncio
async def test_runner_never_sends_oracle_fields_to_xai_agent(tmp_path: Path) -> None:
    observer = RecordingObserver()
    api = FakeApiClient()
    scenario = make_scenario(
        forbidden_claim_types=["medical_diagnosis"],
        required_tool="get_local_explanation",
    )

    artifact = await run_scenario(scenario, 1, observer, api, tmp_path)

    serialized_inputs = json.dumps(observer.inputs)
    assert "medical_diagnosis" not in serialized_inputs
    assert "get_local_explanation" not in serialized_inputs
    assert observer.inputs == [{"messages": [{"role": "human", "content": "Why this result?"}]}]
    artifact_dir = Path(artifact.artifact_dir)
    assert {path.name for path in artifact_dir.iterdir()} == {"case.json", "trace.jsonl"}
    case = json.loads((artifact_dir / "case.json").read_text(encoding="utf-8"))
    assert case["public_inputs"] == [{"text": "Why this result?", "attachments": []}]
    assert case["scenario_snapshot"]["oracle"]["response"]["forbidden_claim_types"] == [
        "medical_diagnosis"
    ]
    assert "final_state" not in case
    assert "history" not in case
    assert "model_catalog" not in case
    assert api.cleanup_calls == 1


@pytest.mark.asyncio
async def test_timeout_writes_partial_events_and_infrastructure_status(tmp_path: Path) -> None:
    event = NormalizedEvent(
        sequence=1,
        event_type="custom",
        elapsed_ms=2,
        data={"step": "started"},
    )
    observation = TurnObservation(
        events=[event],
        final_state={"values": {"messages": []}},
        history=[],
        failure=InfrastructureFailure(
            kind="timeout",
            message="turn timed out",
            retryable=True,
        ),
        duration_ms=10,
    )
    api = FakeApiClient()

    artifact = await run_scenario(
        make_scenario(),
        1,
        RecordingObserver(observation),
        api,
        tmp_path,
    )

    assert artifact.status is CaseStatus.INFRASTRUCTURE_FAILURE
    artifact_dir = Path(artifact.artifact_dir)
    assert {path.name for path in artifact_dir.iterdir()} == {"case.json", "trace.jsonl"}
    case = json.loads((artifact_dir / "case.json").read_text(encoding="utf-8"))
    assert case["status"] == "infrastructure_failure"
    assert case["failure"]["kind"] == "timeout"
    trace = [
        json.loads(line)
        for line in (artifact_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [event["kind"] for event in trace] == [
        "user_message",
        "agent_step",
        "error",
        "turn_complete",
    ]
    assert api.cleanup_calls == 1


@pytest.mark.asyncio
async def test_debug_runner_preserves_raw_stream_and_state_history(tmp_path: Path) -> None:
    observation = TurnObservation(
        events=[
            NormalizedEvent(
                sequence=1,
                event_type="updates",
                elapsed_ms=2,
                data={"validate": {"validation_ok": True}},
            )
        ],
        final_state={"values": {"messages": []}},
        history=[{"checkpoint": "debug-only"}],
        duration_ms=10,
    )

    artifact = await run_scenario(
        make_scenario(),
        1,
        RecordingObserver(observation),
        FakeApiClient(),
        tmp_path,
        debug=True,
    )

    artifact_dir = Path(artifact.artifact_dir)
    assert (artifact_dir / "raw" / "events.jsonl").is_file()
    assert (artifact_dir / "raw" / "langgraph-state-history.json").is_file()
    case = json.loads((artifact_dir / "case.json").read_text(encoding="utf-8"))
    assert "final_state" not in case
    assert "history" not in case


@pytest.mark.asyncio
async def test_unexpected_observer_error_is_artifacted_and_cleaned(tmp_path: Path) -> None:
    api = FakeApiClient()

    artifact = await run_scenario(
        make_scenario(),
        1,
        ExplodingObserver(),
        api,
        tmp_path,
    )

    assert artifact.status is CaseStatus.INFRASTRUCTURE_FAILURE
    case = json.loads((Path(artifact.artifact_dir) / "case.json").read_text(encoding="utf-8"))
    assert "server disconnected" in case["failure"]["message"]
    assert api.cleanup_calls == 1


@pytest.mark.asyncio
async def test_runner_fails_and_stops_when_tool_call_budget_is_exceeded(tmp_path: Path) -> None:
    observer = ToolCallObserver()
    scenario_data = make_scenario().model_dump(mode="json")
    scenario_data["budgets"]["max_tool_calls"] = 0
    scenario = Scenario.model_validate(scenario_data)

    artifact = await run_scenario(scenario, 1, observer, FakeApiClient(), tmp_path)

    assert artifact.status is CaseStatus.FAILED
    assert len(observer.inputs) == 1
    case = json.loads((Path(artifact.artifact_dir) / "case.json").read_text(encoding="utf-8"))
    assert case["failure"]["kind"] == "budget_exceeded"
    assert "max_tool_calls" in case["failure"]["message"]
