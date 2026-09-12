from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
import uuid

from pydantic import BaseModel, ConfigDict, Field

from simxai_eval.api_client import EvalApiClient
from simxai_eval.artifacts import ArtifactWriter, redact_secrets, sha256_path
from simxai_eval.contracts import (
    ArtifactReference,
    CaseArtifact,
    CaseStatus,
    FailureRecord,
    RuntimeSummary,
    Scenario,
    UserTurn,
)
from simxai_eval.events import (
    ObservedToolCall,
    ObservedToolResult,
    ObservedTrace,
    build_canonical_trace,
    extract_trace,
)
from simxai_eval.langgraph_observer import (
    InfrastructureFailure,
    LangGraphObserver,
    TurnObservation,
)


class CaseRunArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_run_id: str
    scenario_id: str
    repetition: int = Field(ge=1)
    thread_id: str | None = None
    status: CaseStatus
    artifact_dir: str
    case_path: str


RunnerFailure = InfrastructureFailure | FailureRecord


def build_run_id(scenario_id: str, repetition: int) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    suffix = uuid.uuid4().hex[:8]
    return f"case-{timestamp}-r{repetition}-{suffix}"


async def _resolve_model_setup(
    scenario: Scenario,
    api: EvalApiClient,
) -> dict[str, str]:
    catalog = await api.list_models()
    model_ids: dict[str, str] = {}
    for fixture in scenario.setup.models:
        matches = [
            model for model in catalog
            if model.get("name") == fixture.catalog_name
        ]
        if not matches:
            raise ValueError(
                f"Required uploaded model is missing: {fixture.catalog_name!r}"
            )
        if len(matches) > 1:
            raise ValueError(
                f"Uploaded model name is ambiguous: {fixture.catalog_name!r}"
            )
        model_id = matches[0].get("model_id")
        if not isinstance(model_id, str) or not model_id:
            raise ValueError(
                f"Uploaded model has no model_id: {fixture.catalog_name!r}"
            )
        model_ids[fixture.alias] = model_id
    return model_ids


def _attachment_paths(scenario: Scenario) -> dict[str, Path]:
    return {fixture.alias: Path(fixture.path) for fixture in scenario.setup.attachments}


def _infrastructure_failure(exc: Exception, stage: str) -> InfrastructureFailure:
    return InfrastructureFailure(
        kind="sdk_error",
        message=f"{stage} failed: {type(exc).__name__}: {exc}",
        retryable=False,
    )


def _alias_trace_models(
    trace: ObservedTrace,
    model_ids: dict[str, str],
) -> ObservedTrace:
    """Replace run-specific model UUIDs with stable fixture aliases."""
    aliases = {model_id: alias for alias, model_id in model_ids.items()}
    calls: list[ObservedToolCall] = []
    for call in trace.tool_calls:
        arguments = dict(call.arguments)
        actual_model = arguments.get("model_id")
        if actual_model in aliases:
            arguments["model_id"] = aliases[actual_model]
        selected_model = call.selected_model_id
        calls.append(
            call.model_copy(
                update={
                    "arguments": arguments,
                    "selected_model_id": aliases.get(selected_model, selected_model),
                }
            )
        )
    results: list[ObservedToolResult] = []
    for result in trace.tool_results:
        payload = result.payload
        if isinstance(payload, dict) and payload.get("model_id") in aliases:
            payload = dict(payload)
            payload["model_id"] = aliases[payload["model_id"]]
        results.append(result.model_copy(update={"payload": payload}))
    return trace.model_copy(update={"tool_calls": calls, "tool_results": results})


def _turn_traces(
    observations: list[TurnObservation],
    model_ids: dict[str, str],
    failure: RunnerFailure | None,
) -> list[ObservedTrace]:
    traces: list[ObservedTrace] = []
    previous_state: object | None = None
    for observation in observations:
        trace = extract_trace(
            observation.events,
            observation.final_state,
            previous_state=previous_state,
        )
        previous_state = observation.final_state
        if observation.failure is not None:
            trace = trace.model_copy(
                update={"errors": [*trace.errors, observation.failure.message]}
            )
        traces.append(_alias_trace_models(trace, model_ids))
    if failure is not None:
        if traces and failure.message not in traces[-1].errors:
            traces[-1] = traces[-1].model_copy(
                update={"errors": [*traces[-1].errors, failure.message]}
            )
        elif not traces:
            traces.append(ObservedTrace(errors=[failure.message]))
    return traces


def _write_case_artifacts(
    writer: ArtifactWriter,
    scenario: Scenario,
    case_run_id: str,
    repetition: int,
    thread_id: str | None,
    public_inputs: list[dict[str, object]],
    observations: list[TurnObservation],
    status: CaseStatus,
    failure: RunnerFailure | None,
    started_at: datetime,
    model_ids: dict[str, str],
    debug: bool,
) -> CaseArtifact:
    traces = _turn_traces(observations, model_ids, failure)
    canonical_trace = build_canonical_trace(
        public_inputs,
        traces,
        [observation.duration_ms for observation in observations],
    )
    trace_path = writer.write_jsonl("trace.jsonl", canonical_trace)
    if debug:
        writer.write_jsonl(
            "raw/events.jsonl",
            [event for observation in observations for event in observation.events],
        )
        writer.write_json(
            "raw/langgraph-state-history.json",
            [
                {
                    "final_state": observation.final_state,
                    "history": observation.history,
                }
                for observation in observations
            ],
        )
    trace_reference = ArtifactReference(
        path="trace.jsonl",
        sha256=sha256_path(trace_path),
        size_bytes=trace_path.stat().st_size,
        media_type="application/jsonl",
    )
    case = CaseArtifact(
        case_run_id=case_run_id,
        scenario_id=scenario.id,
        repetition=repetition,
        status=status,
        started_at=started_at,
        completed_at=datetime.now(timezone.utc),
        thread_id=thread_id,
        scenario_snapshot=redact_secrets(scenario.model_dump(mode="json")),
        public_inputs=[UserTurn.model_validate(item) for item in public_inputs],
        model_aliases=model_ids,
        runtime=RuntimeSummary(
            duration_ms=sum(item.duration_ms for item in observations),
            turns_completed=len(observations),
        ),
        failure=(
            FailureRecord.model_validate(failure.model_dump(mode="json"))
            if failure is not None
            else None
        ),
        trace=trace_reference,
    )
    writer.write_json("case.json", case)
    return case


async def run_scenario(
    scenario: Scenario,
    repetition: int,
    observer: LangGraphObserver,
    api: EvalApiClient,
    results_root: Path,
    debug: bool = False,
) -> CaseRunArtifact:
    if repetition < 1 or repetition > scenario.repetitions:
        raise ValueError("repetition is outside the scenario repetition range")
    case_run_id = build_run_id(scenario.id, repetition)
    writer = ArtifactWriter(
        results_root / case_run_id / scenario.id / str(repetition)
    )

    started_at = datetime.now(timezone.utc)
    public_inputs: list[dict[str, object]] = []
    observations: list[TurnObservation] = []
    thread_id: str | None = None
    failure: RunnerFailure | None = None
    status = CaseStatus.COMPLETED
    model_ids: dict[str, str] = {}
    previous_state: object | None = None
    tool_call_count = 0

    try:
        async with api.owned_setup(case_run_id) as ownership:
            try:
                thread_id = await observer.create_thread(
                    metadata={"eval_run_id": case_run_id}
                )
                if thread_id not in ownership.thread_ids:
                    ownership.thread_ids.append(thread_id)
                model_ids = await _resolve_model_setup(scenario, api)
                attachments = _attachment_paths(scenario)
                for turn in scenario.turns:
                    for alias in turn.user.attachments:
                        if alias not in attachments:
                            raise ValueError(f"Unknown attachment fixture alias: {alias}")
                        await api.upload_instance(
                            attachments[alias],
                            thread_id,
                            ownership,
                        )
                    public_inputs.append(
                        {"text": turn.user.text, "attachments": turn.user.attachments}
                    )
                    observation = await observer.run_turn(
                        thread_id,
                        turn.user.text,
                        scenario.budgets.timeout_seconds,
                    )
                    observations.append(observation)
                    if observation.failure is not None:
                        failure = observation.failure
                        status = CaseStatus.INFRASTRUCTURE_FAILURE
                        break
                    observed_trace = extract_trace(
                        observation.events,
                        observation.final_state,
                        previous_state=previous_state,
                    )
                    previous_state = observation.final_state
                    tool_call_count += len(observed_trace.tool_calls)
                    max_tool_calls = scenario.budgets.max_tool_calls
                    if max_tool_calls is not None and tool_call_count > max_tool_calls:
                        failure = FailureRecord(
                            kind="budget_exceeded",
                            message=(
                                f"max_tool_calls exceeded: observed {tool_call_count}, "
                                f"limit {max_tool_calls}"
                            ),
                            retryable=False,
                        )
                        status = CaseStatus.FAILED
                        break
            except Exception as exc:
                failure = _infrastructure_failure(exc, "scenario execution")
                status = CaseStatus.INFRASTRUCTURE_FAILURE

            if thread_id is not None:
                delete_thread = getattr(observer, "delete_thread", None)
                if callable(delete_thread):
                    try:
                        await delete_thread(thread_id)
                    except Exception as exc:
                        failure = _infrastructure_failure(exc, "resource cleanup")
                        status = CaseStatus.INFRASTRUCTURE_FAILURE
    except Exception as exc:
        failure = _infrastructure_failure(exc, "resource cleanup")
        status = CaseStatus.INFRASTRUCTURE_FAILURE
    _write_case_artifacts(
        writer,
        scenario,
        case_run_id,
        repetition,
        thread_id,
        public_inputs,
        observations,
        status,
        failure,
        started_at,
        model_ids,
        debug,
    )

    return CaseRunArtifact(
        case_run_id=case_run_id,
        scenario_id=scenario.id,
        repetition=repetition,
        thread_id=thread_id,
        status=status,
        artifact_dir=str(writer.root),
        case_path=str(writer.root / "case.json"),
    )


async def run_suite(
    scenarios: list[Scenario],
    observer: LangGraphObserver,
    api: EvalApiClient,
    results_root: Path,
    max_concurrency: int = 4,
    debug: bool = False,
) -> list[CaseRunArtifact]:
    if max_concurrency < 1:
        raise ValueError("max_concurrency must be positive")
    semaphore = asyncio.Semaphore(max_concurrency)

    async def run_one(scenario: Scenario, repetition: int) -> CaseRunArtifact:
        async with semaphore:
            return await run_scenario(
                scenario,
                repetition,
                observer,
                api,
                results_root,
                debug=debug,
            )

    tasks = [
        run_one(scenario, repetition)
        for scenario in scenarios
        for repetition in range(1, scenario.repetitions + 1)
    ]
    return list(await asyncio.gather(*tasks))
