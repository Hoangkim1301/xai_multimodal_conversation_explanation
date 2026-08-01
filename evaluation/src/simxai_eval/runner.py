from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
import uuid

from pydantic import BaseModel, ConfigDict, Field
import yaml

from simxai_eval.api_client import EvalApiClient, TestOwnership
from simxai_eval.artifacts import ArtifactWriter, redact_secrets, sha256_path
from simxai_eval.contracts import (
    ArtifactReference,
    CaseStatus,
    RunManifest,
    Scenario,
)
from simxai_eval.events import (
    ObservedToolCall,
    ObservedToolResult,
    ObservedTrace,
    extract_trace,
)
from simxai_eval.langgraph_observer import (
    InfrastructureFailure,
    LangGraphObserver,
    TurnObservation,
)


class CaseRunArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    scenario_id: str
    repetition: int = Field(ge=1)
    thread_id: str | None = None
    status: CaseStatus
    artifact_dir: str
    observations: list[TurnObservation] = Field(default_factory=list)
    trace: ObservedTrace = Field(default_factory=ObservedTrace)
    failure: InfrastructureFailure | None = None


def build_run_id(scenario_id: str, repetition: int) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    suffix = uuid.uuid4().hex[:8]
    return f"case-{timestamp}-r{repetition}-{suffix}"


def _load_metadata(path: str | None) -> dict[str, Any]:
    if path is None:
        raise ValueError("Model fixture requires metadata_path")
    metadata_path = Path(path)
    text = metadata_path.read_text(encoding="utf-8")
    if metadata_path.suffix.casefold() == ".json":
        payload = json.loads(text)
    else:
        payload = yaml.safe_load(text)
    if not isinstance(payload, dict):
        raise ValueError(f"Model metadata must be a mapping: {metadata_path}")
    return payload


async def _upload_setup(
    scenario: Scenario,
    api: EvalApiClient,
    ownership: TestOwnership,
) -> dict[str, str]:
    model_ids: dict[str, str] = {}
    for fixture in scenario.setup.models:
        response = await api.upload_model(
            Path(fixture.path),
            _load_metadata(fixture.metadata_path),
            ownership,
        )
        model_id = str(response["model_id"])
        model_ids[fixture.alias] = model_id
        if fixture.training_data_path:
            await api.upload_training_data(
                model_id,
                Path(fixture.training_data_path),
                ownership,
            )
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


def _write_case_artifacts(
    writer: ArtifactWriter,
    scenario: Scenario,
    run_id: str,
    repetition: int,
    thread_id: str | None,
    observations: list[TurnObservation],
    status: CaseStatus,
    failure: InfrastructureFailure | None,
    started_at: datetime,
    model_ids: dict[str, str],
) -> tuple[ObservedTrace, RunManifest]:
    events = [event for observation in observations for event in observation.events]
    final_state = observations[-1].final_state if observations else {}
    trace = _alias_trace_models(extract_trace(events, final_state), model_ids)
    writer.write_jsonl("events.jsonl", events)
    writer.write_json(
        "messages.json",
        [
            {
                "final_state": observation.final_state,
                "history": observation.history,
            }
            for observation in observations
        ],
    )
    writer.write_json("tool-calls.json", trace.tool_calls)
    writer.write_json("tool-outputs.json", trace.tool_results)
    writer.write_json("model-fixtures.json", model_ids)
    writer.write_json(
        "runtime.json",
        {
            "status": status.value,
            "failure": failure,
            "turns_completed": len(observations),
            "duration_ms": sum(item.duration_ms for item in observations),
        },
    )
    artifact_references = [
        ArtifactReference(
            path=path.relative_to(writer.root).as_posix(),
            sha256=sha256_path(path),
            size_bytes=path.stat().st_size,
            media_type=("application/jsonl" if path.suffix == ".jsonl" else "application/json"),
        )
        for path in sorted(writer.root.iterdir())
        if path.is_file()
    ]
    manifest = RunManifest(
        schema_version=1,
        run_id=run_id,
        scenario_id=scenario.id,
        repetition=repetition,
        status=status,
        started_at=started_at,
        completed_at=datetime.now(timezone.utc),
        thread_id=thread_id,
        artifacts=artifact_references,
        provenance={"execution_profile": "live_server"},
    )
    writer.write_json("run-manifest.json", manifest)
    return trace, manifest


async def run_scenario(
    scenario: Scenario,
    repetition: int,
    observer: LangGraphObserver,
    api: EvalApiClient,
    results_root: Path,
) -> CaseRunArtifact:
    if repetition < 1 or repetition > scenario.repetitions:
        raise ValueError("repetition is outside the scenario repetition range")
    run_id = build_run_id(scenario.id, repetition)
    writer = ArtifactWriter(results_root / run_id / scenario.id / str(repetition))
    scenario_payload = scenario.model_dump(mode="json")
    snapshot = yaml.safe_dump(
        redact_secrets(scenario_payload),
        sort_keys=True,
        allow_unicode=True,
    )
    writer.write_text("scenario.snapshot.yaml", snapshot)
    public_inputs = [
        {"text": turn.user.text, "attachments": turn.user.attachments}
        for turn in scenario.turns
    ]
    writer.write_json("public-inputs.json", public_inputs)

    started_at = datetime.now(timezone.utc)
    observations: list[TurnObservation] = []
    thread_id: str | None = None
    failure: InfrastructureFailure | None = None
    status = CaseStatus.COMPLETED
    trace = ObservedTrace()
    model_ids: dict[str, str] = {}
    artifacts_written = False

    try:
        async with api.owned_setup(run_id) as ownership:
            try:
                thread_id = await observer.create_thread(metadata={"eval_run_id": run_id})
                if thread_id not in ownership.thread_ids:
                    ownership.thread_ids.append(thread_id)
                model_ids = await _upload_setup(scenario, api, ownership)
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
            except Exception as exc:
                failure = _infrastructure_failure(exc, "scenario execution")
                status = CaseStatus.INFRASTRUCTURE_FAILURE

            trace, _ = _write_case_artifacts(
                writer,
                scenario,
                run_id,
                repetition,
                thread_id,
                observations,
                status,
                failure,
                started_at,
                model_ids,
            )
            artifacts_written = True
            if thread_id is not None:
                delete_thread = getattr(observer, "delete_thread", None)
                if callable(delete_thread):
                    await delete_thread(thread_id)
    except Exception as exc:
        cleanup_failure = _infrastructure_failure(exc, "resource cleanup")
        failure = cleanup_failure
        status = CaseStatus.INFRASTRUCTURE_FAILURE
        if artifacts_written:
            writer.write_json("cleanup-error.json", cleanup_failure)
        else:
            trace, _ = _write_case_artifacts(
                writer,
                scenario,
                run_id,
                repetition,
                thread_id,
                observations,
                status,
                failure,
                started_at,
                model_ids,
            )

    return CaseRunArtifact(
        run_id=run_id,
        scenario_id=scenario.id,
        repetition=repetition,
        thread_id=thread_id,
        status=status,
        artifact_dir=str(writer.root),
        observations=observations,
        trace=trace,
        failure=failure,
    )


async def run_suite(
    scenarios: list[Scenario],
    observer: LangGraphObserver,
    api: EvalApiClient,
    results_root: Path,
    max_concurrency: int = 4,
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
            )

    tasks = [
        run_one(scenario, repetition)
        for scenario in scenarios
        for repetition in range(1, scenario.repetitions + 1)
    ]
    return list(await asyncio.gather(*tasks))
