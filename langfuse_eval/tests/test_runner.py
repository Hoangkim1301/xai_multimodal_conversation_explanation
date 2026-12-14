"""Offline tests for the per-case runner over the real SSE path (plan Task 4).

The fakes implement the ``RunnerClient`` protocol in memory: a scripted
LangGraph client (thread state as message dicts per turn), an in-memory FastAPI
stub (uploads and deletes recorded) and a counting clock.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from langfuse_eval.runner import RunnerDeps, run_case

REPO_ROOT = Path(__file__).resolve().parents[2]


def ai_message(
    content: Any,
    *,
    tool_calls: list[dict[str, Any]] | None = None,
    llm_name: str | None = "gpt-oss:120b",
) -> dict[str, Any]:
    message: dict[str, Any] = {"type": "ai", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    if llm_name is not None:
        message["additional_kwargs"] = {"metadata": {"llm_name": llm_name}}
    return message


def tool_message(call_id: str, name: str, content: Any) -> dict[str, Any]:
    if not isinstance(content, str):
        content = json.dumps(content)
    return {"type": "tool", "tool_call_id": call_id, "name": name, "content": content}


def human_message(text: str) -> dict[str, Any]:
    return {"type": "human", "content": text}


def prediction_payload(model_id: str = "heart-risk") -> dict[str, Any]:
    return {
        "prediction": "high",
        "predicted_label": "high",
        "model_used": {"model_id": model_id, "name": model_id, "modality": "tabular"},
    }


def turn1_messages() -> list[dict[str, Any]]:
    return [
        human_message("Predict."),
        ai_message(
            "",
            tool_calls=[
                {
                    "name": "get_prediction",
                    "args": {"model_id": "heart-risk", "instance": {"age": 58}},
                    "id": "call_1",
                }
            ],
        ),
        tool_message("call_1", "get_prediction", prediction_payload()),
        ai_message("The model predicts high risk."),
    ]


def turn2_messages() -> list[dict[str, Any]]:
    return [
        human_message("Why?"),
        ai_message(
            "",
            tool_calls=[
                {
                    "name": "get_local_explanation",
                    "args": {"model_id": "heart-risk", "instance": {"age": 58}},
                    "id": "call_2",
                }
            ],
        ),
        tool_message("call_2", "get_local_explanation", {"weights": {"age": 0.5}}),
        ai_message("Because of cholesterol."),
    ]


def case_dict(
    *,
    models: list[dict[str, str]] | None = None,
    turns: list[dict[str, Any]] | None = None,
    max_tool_calls: int | None = 8,
    timeout_seconds: float = 5.0,
) -> dict[str, Any]:
    return {
        "id": "pred-and-explain-001",
        "input": {
            "models": models
            if models is not None
            else [{"alias": "heart-risk", "catalog_name": "heart-risk"}],
            "turns": turns
            if turns is not None
            else [{"text": "Predict.", "attachments": []}, {"text": "Why?", "attachments": []}],
        },
        "expected_output": {},
        "metadata": {
            "suite": "smoke",
            "budgets": {
                "max_agent_turns": 24,
                "timeout_seconds": timeout_seconds,
                "max_tool_calls": max_tool_calls,
            },
        },
    }


class FakeClock:
    def __init__(self) -> None:
        self._now = 0.0

    def __call__(self) -> float:
        self._now += 0.05
        return self._now


class _Runs:
    """Namespace mirroring the SDK's ``client.runs.stream`` entry point."""

    def __init__(self, graph: FakeGraph) -> None:
        self._graph = graph

    def stream(
        self,
        thread_id: str,
        assistant_id: str,
        *,
        input: dict[str, Any] | None = None,
        stream_mode: list[str] | None = None,
        context: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AsyncIterator[Any]:
        return self._graph._open_stream(thread_id, assistant_id, input, context, metadata)


class _Threads:
    """Namespace mirroring the SDK's ``client.threads`` entry points."""

    def __init__(self, graph: FakeGraph) -> None:
        self._graph = graph

    async def create(
        self, *, graph_id: str | None = None, supersteps: list[dict[str, Any]] | None = None
    ) -> dict[str, Any]:
        if self._graph.fail_seed and supersteps:
            raise RuntimeError("seed exploded")
        self._graph.created += 1
        thread_id = f"thread-{self._graph.created}"
        self._graph.threads_by_id[thread_id] = []
        self._graph.create_calls.append({"graph_id": graph_id, "supersteps": supersteps})
        for step in supersteps or []:
            for update in step["updates"]:
                self._graph.threads_by_id[thread_id].extend(update["values"]["messages"])
        return {"thread_id": thread_id}

    async def get_state(self, thread_id: str) -> dict[str, Any]:
        return {"values": {"messages": list(self._graph.threads_by_id[thread_id])}}

    async def delete(self, thread_id: str) -> None:
        self._graph.deleted.append(thread_id)


class FakeGraph:
    """Scripted LangGraph SDK client: appends each turn's messages on consume."""

    def __init__(self, script: list[list[dict[str, Any]]]) -> None:
        self.script = script
        self.threads_by_id: dict[str, list[dict[str, Any]]] = {}
        self.created = 0
        self.create_calls: list[dict[str, Any]] = []
        self.fail_seed = False
        self.deleted: list[str] = []
        self.run_calls: list[dict[str, Any]] = []
        self.runs = _Runs(self)
        self.threads = _Threads(self)

    def _open_stream(
        self,
        thread_id: str,
        assistant_id: str,
        input: dict[str, Any] | None,
        context: dict[str, Any] | None,
        metadata: dict[str, Any] | None,
    ) -> AsyncIterator[Any]:
        assert assistant_id == "xai_agent"
        assert input is not None and isinstance(input.get("messages"), list)
        text = str(input["messages"][0]["content"])
        index = len(self.run_calls)
        self.run_calls.append(
            {"thread_id": thread_id, "text": text, "metadata": metadata, "context": context}
        )
        messages = self.script[index] if index < len(self.script) else []

        async def stream() -> AsyncIterator[Any]:
            for message in messages:
                yield {"event": "messages", "data": message}
            self.threads_by_id[thread_id].extend(messages)

        return stream()


class HangingGraph(FakeGraph):
    """A client whose stream never ends (for the timeout test)."""

    def _open_stream(
        self,
        thread_id: str,
        assistant_id: str,
        input: dict[str, Any] | None,
        context: dict[str, Any] | None,
        metadata: dict[str, Any] | None,
    ) -> AsyncIterator[Any]:
        self.run_calls.append(
            {
                "thread_id": thread_id,
                "text": str(input["messages"][0]["content"]),
                "metadata": metadata,
            }
        )

        async def stream() -> AsyncIterator[Any]:
            await asyncio.sleep(3600)
            yield {}

        return stream()


class FakeApi:
    def __init__(self, models: list[dict[str, Any]]) -> None:
        self.models = models
        self.uploads: list[dict[str, Any]] = []
        self.deleted_instances: list[str] = []
        self.fail_instance_delete = False

    async def get_models(self) -> list[dict[str, Any]]:
        return list(self.models)

    async def upload_instance(
        self,
        *,
        filename: str,
        content: bytes,
        thread_id: str,
        instance_type: str = "auto",
        media_type: str | None = None,
    ) -> dict[str, Any]:
        self.uploads.append(
            {
                "filename": filename,
                "content": content,
                "thread_id": thread_id,
                "instance_type": instance_type,
                "media_type": media_type,
            }
        )
        return {"instance_id": f"inst-{len(self.uploads)}", "thread_id": thread_id}

    async def delete_thread_instance(self, thread_id: str) -> None:
        if self.fail_instance_delete:
            raise RuntimeError("instance delete exploded")
        self.deleted_instances.append(thread_id)


class ExpiringAttachment:
    """Media-reference stand-in whose first fetch expires (HTTP 410)."""

    def __init__(self) -> None:
        self.calls = 0

    async def fetch_bytes(self) -> bytes:
        self.calls += 1
        if self.calls == 1:
            error = RuntimeError("HTTP 410 Gone: media expired")
            error.status_code = 410  # type: ignore[attr-defined]
            raise error
        return b"fresh-png-bytes"


@pytest.fixture
def catalog() -> list[dict[str, Any]]:
    return [
        {"model_id": "uuid-heart", "name": "heart-risk", "modality": "tabular"},
        {"model_id": "uuid-mnist", "name": "mnist_model_scripted", "modality": "image"},
    ]


def make_deps(graph: Any, api: FakeApi) -> RunnerDeps:
    from langfuse_eval.api_client import RunnerClient

    return RunnerDeps(api=RunnerClient(api=api, graph=graph), now=FakeClock())


def run(case: dict[str, Any], deps: RunnerDeps) -> Any:
    return asyncio.run(run_case(case, deps=deps))


def test_happy_two_turn_case_builds_transcript_and_cleans_up(catalog: list[dict[str, Any]]) -> None:
    graph = FakeGraph([turn1_messages(), turn2_messages()])
    api = FakeApi(catalog)
    result = run(case_dict(), make_deps(graph, api))

    assert result.failure is None
    assert result.thread_id == "thread-1"
    assert result.model_aliases == {"heart-risk": "uuid-heart"}
    assert result.resolved_models == {"heart-risk": "uuid-heart"}
    assert len(result.transcript.turns) == 2
    first, second = result.transcript.turns
    assert first.user == "Predict."
    assert [call.name for call in first.tool_calls] == ["get_prediction"]
    assert first.tool_calls[0].routed_model_id == "heart-risk"
    assert first.answer == "The model predicts high risk."
    assert first.llm_name == "gpt-oss:120b"
    assert first.ended == "ok"
    assert second.user == "Why?"
    assert [call.name for call in second.tool_calls] == ["get_local_explanation"]
    assert second.answer == "Because of cholesterol."
    assert len(result.per_turn_durations) == 2
    assert all(duration > 0 for duration in result.per_turn_durations)
    assert api.deleted_instances == ["thread-1"]
    assert graph.deleted == ["thread-1"]
    # Only the two scenario turns were streamed.
    assert len(graph.run_calls) == 2
    assert graph.run_calls[0]["text"] == "Predict."
    assert graph.run_calls[1]["text"] == "Why?"


def test_run_labels_carry_session_id_and_tags(catalog: list[dict[str, Any]]) -> None:
    graph = FakeGraph([turn1_messages()])
    api = FakeApi(catalog)
    run(case_dict(turns=[{"text": "Predict.", "attachments": []}]), make_deps(graph, api))
    metadata = graph.run_calls[0]["metadata"]
    assert metadata["langfuse_session_id"] == "pred-and-explain-001"
    assert metadata["langfuse_tags"] == ["eval", "smoke"]


def test_run_context_loads_only_the_scenario_models(catalog: list[dict[str, Any]]) -> None:
    graph = FakeGraph([turn1_messages(), []])
    api = FakeApi(catalog)
    run(case_dict(), make_deps(graph, api))

    # The catalog holds two models; the scenario names one, so only that one is loaded.
    assert [call["context"] for call in graph.run_calls] == [
        {"thread_id": "thread-1", "available_model_ids": ["uuid-heart"]}
    ] * 2


def test_missing_model_fails_before_thread_creation(catalog: list[dict[str, Any]]) -> None:
    graph = FakeGraph([])
    api = FakeApi(catalog)
    result = run(
        case_dict(models=[{"alias": "heart-risk", "catalog_name": "missing-model"}]),
        make_deps(graph, api),
    )

    assert result.failure is not None
    assert result.failure.kind == "infra_sdk_error"
    assert "missing-model" in result.failure.message
    assert graph.created == 0
    assert api.uploads == []
    assert result.transcript.turns == []
    assert result.model_aliases == {}


def test_ambiguous_model_name_fails_before_thread_creation(catalog: list[dict[str, Any]]) -> None:
    graph = FakeGraph([])
    api = FakeApi(
        catalog + [{"model_id": "uuid-heart-2", "name": "heart-risk", "modality": "tabular"}]
    )
    result = run(case_dict(), make_deps(graph, api))
    assert result.failure is not None
    assert result.failure.kind == "infra_sdk_error"
    assert "ambiguous" in result.failure.message.casefold()
    assert graph.created == 0


def test_budget_breach_does_not_stop_subsequent_turns(catalog: list[dict[str, Any]]) -> None:
    third = [
        human_message("And the data?"),
        ai_message("The dataset has 4 features.", llm_name="gpt-oss:120b"),
    ]
    graph = FakeGraph([turn1_messages(), turn2_messages(), third])
    api = FakeApi(catalog)
    result = run(case_dict(max_tool_calls=1), make_deps(graph, api))

    # The budget is a soft score now: an overrun records no failure and later turns still run.
    assert result.failure is None
    assert len(graph.run_calls) == len(result.transcript.turns)
    assert len(result.transcript.turns) >= 2
    assert api.deleted_instances == [result.thread_id]
    assert graph.deleted == [result.thread_id]


def test_turn_timeout_fails_with_infra_timeout(catalog: list[dict[str, Any]]) -> None:
    graph = HangingGraph([turn1_messages(), turn2_messages()])
    api = FakeApi(catalog)
    result = run(
        case_dict(
            turns=[{"text": "Predict.", "attachments": []}, {"text": "Why?", "attachments": []}],
            timeout_seconds=0.05,
        ),
        make_deps(graph, api),
    )

    assert result.failure is not None
    assert result.failure.kind == "infra_timeout"
    assert result.failure.retryable is True
    assert len(result.transcript.turns) == 1
    assert result.transcript.turns[0].ended == "timeout"
    # The follow-up turn was not sent after the timeout.
    assert len(graph.run_calls) == 1
    assert api.deleted_instances == [result.thread_id]


def test_cleanup_failure_is_logged_and_not_a_case_failure(
    catalog: list[dict[str, Any]], caplog: pytest.LogCaptureFixture
) -> None:
    graph = FakeGraph([turn1_messages()])
    api = FakeApi(catalog)
    api.fail_instance_delete = True
    with caplog.at_level(logging.WARNING, logger="langfuse_eval.runner"):
        result = run(
            case_dict(turns=[{"text": "Predict.", "attachments": []}]), make_deps(graph, api)
        )

    assert result.failure is None
    assert len(result.transcript.turns) == 1
    assert result.thread_id in graph.deleted
    assert any("cleanup" in record.message.casefold() for record in caplog.records)


def test_media_expiry_triggers_one_refetch_and_retry(catalog: list[dict[str, Any]]) -> None:
    graph = FakeGraph([turn1_messages()])
    api = FakeApi(catalog)
    attachment = ExpiringAttachment()
    refetched: list[Any] = []

    async def refetch(stale: Any) -> Any:
        refetched.append(stale)
        return stale

    deps = make_deps(graph, api)
    deps.refetch_attachment = refetch
    result = run(
        case_dict(turns=[{"text": "Predict.", "attachments": [attachment]}]),
        deps,
    )

    assert result.failure is None
    assert attachment.calls == 2
    assert len(refetched) == 1
    assert api.uploads[0]["content"] == b"fresh-png-bytes"
    assert api.uploads[0]["thread_id"] == "thread-1"


def test_attachment_upload_failure_fails_the_case(catalog: list[dict[str, Any]]) -> None:
    class BrokenAttachment:
        async def fetch_bytes(self) -> bytes:
            error = RuntimeError("HTTP 500 server error")
            error.status_code = 500  # type: ignore[attr-defined]
            raise error

    graph = FakeGraph([turn1_messages()])
    api = FakeApi(catalog)
    result = run(
        case_dict(turns=[{"text": "Predict.", "attachments": [BrokenAttachment()]}]),
        make_deps(graph, api),
    )

    assert result.failure is not None
    assert result.failure.kind == "infra_sdk_error"
    assert api.uploads == []
    assert result.transcript.turns == []
    assert api.deleted_instances == [result.thread_id]


def test_stream_sdk_error_fails_the_case_and_keeps_partial_transcript(
    catalog: list[dict[str, Any]],
) -> None:
    class ExplodingGraph(FakeGraph):
        def _open_stream(
            self,
            thread_id: str,
            assistant_id: str,
            input: dict[str, Any] | None,
            context: dict[str, Any] | None,
            metadata: dict[str, Any] | None,
        ) -> AsyncIterator[Any]:
            self.run_calls.append(
                {
                    "thread_id": thread_id,
                    "text": str(input["messages"][0]["content"]),
                    "metadata": metadata,
                }
            )

            async def stream() -> AsyncIterator[Any]:
                raise RuntimeError("connection reset")
                yield {}

            return stream()

    graph = ExplodingGraph([turn1_messages(), turn2_messages()])
    api = FakeApi(catalog)
    result = run(case_dict(), make_deps(graph, api))

    assert result.failure is not None
    assert result.failure.kind == "infra_sdk_error"
    assert result.failure.retryable is True
    assert len(graph.run_calls) == 1
    assert api.deleted_instances == [result.thread_id]
    assert graph.deleted == [result.thread_id]


def test_state_capture_failure_fails_the_case(catalog: list[dict[str, Any]]) -> None:
    class BrokenStateGraph(FakeGraph):
        def __init__(self, script: list[list[dict[str, Any]]]) -> None:
            super().__init__(script)

            class BrokenThreads(_Threads):
                async def get_state(self, thread_id: str) -> dict[str, Any]:
                    raise RuntimeError("state vanished")

            self.threads = BrokenThreads(self)

    graph = BrokenStateGraph([turn1_messages()])
    api = FakeApi(catalog)
    result = run(case_dict(turns=[{"text": "Predict.", "attachments": []}]), make_deps(graph, api))

    assert result.failure is not None
    assert result.failure.kind == "infra_sdk_error"
    assert result.transcript.turns == []
    assert graph.deleted == [result.thread_id]


def test_fixture_path_attachment_is_uploaded(catalog: list[dict[str, Any]], tmp_path: Path) -> None:
    image = tmp_path / "digit.png"
    image.write_bytes(b"png-bytes-from-disk")
    graph = FakeGraph([turn1_messages()])
    api = FakeApi(catalog)
    result = run(
        case_dict(turns=[{"text": "Predict.", "attachments": [str(image)]}]),
        make_deps(graph, api),
    )

    assert result.failure is None
    assert api.uploads[0]["content"] == b"png-bytes-from-disk"
    assert api.uploads[0]["media_type"] == "image/png"


def test_attachment_survives_a_pydantic_item(catalog: list[dict[str, Any]]) -> None:
    """The SDK hands the task a pydantic item; its media references must stay objects.

    Live run 2026-11-11: ``model_dump(mode="json")`` turned the reference into a dict
    and every image case failed with ``unsupported attachment: dict``.
    """
    from pydantic import BaseModel, ConfigDict

    class MediaRef:
        content_type = "image/png"

        async def fetch_bytes(self) -> bytes:
            return b"png-bytes"

    class Item(BaseModel):
        model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")
        id: str
        input: Any
        metadata: Any = None
        expected_output: Any = None

    raw = case_dict(turns=[{"text": "Predict.", "attachments": [MediaRef()]}])
    item = Item(id=raw["id"], input=raw["input"], metadata=raw.get("metadata"))

    graph = FakeGraph([turn1_messages()])
    api = FakeApi(catalog)
    result = run(item, make_deps(graph, api))

    assert result.failure is None
    assert api.uploads[0]["content"] == b"png-bytes"
    assert api.uploads[0]["media_type"] == "image/png"


def test_synchronous_fetch_bytes_uploads_the_attachment(catalog: list[dict[str, Any]]) -> None:
    """The SDK's ``LangfuseMediaReference.fetch_bytes()`` is synchronous (live 2026-11-11)."""

    class SyncMediaRef:
        content_type = "image/png"

        def fetch_bytes(self) -> bytes:
            return b"sync-png-bytes"

    graph = FakeGraph([turn1_messages()])
    api = FakeApi(catalog)
    result = run(
        case_dict(turns=[{"text": "Predict.", "attachments": [SyncMediaRef()]}]),
        make_deps(graph, api),
    )

    assert result.failure is None
    assert api.uploads[0]["content"] == b"sync-png-bytes"


def test_media_reference_upload_gets_an_extension(catalog: list[dict[str, Any]]) -> None:
    """Media references have no path; the instance route needs an image extension."""

    class NoPathMediaRef:
        content_type = "image/png"

        def fetch_bytes(self) -> bytes:
            return b"png"

    graph = FakeGraph([turn1_messages()])
    api = FakeApi(catalog)
    result = run(
        case_dict(turns=[{"text": "Predict.", "attachments": [NoPathMediaRef()]}]),
        make_deps(graph, api),
    )

    assert result.failure is None
    assert api.uploads[0]["filename"].endswith(".png")


def _write_scenario(tmp_path: Path, scenario_id: str, attachment_path: Path) -> None:
    """A minimal converted-scenario file: id plus the turn attachment paths."""
    import yaml

    scenarios_dir = tmp_path / "langfuse_eval" / "scenarios"
    scenarios_dir.mkdir(parents=True, exist_ok=True)
    case = {
        "id": scenario_id,
        "input": {
            "turns": [
                {"text": "Predict.", "attachments": [str(attachment_path)]},
            ]
        },
    }
    (scenarios_dir / "001-test.yaml").write_text(yaml.safe_dump(case), encoding="utf-8")


def test_runner_prefers_the_local_fixture_over_the_media_reference(
    catalog: list[dict[str, Any]], tmp_path: Path
) -> None:
    """The pushed item's media reference may hold an expired presigned URL; the
    converted scenario file carries the local fixture path, which wins."""

    class NeverFetched:
        content_type = "image/png"

        def fetch_bytes(self) -> bytes:
            raise AssertionError(
                "the media reference must not be fetched when the local fixture exists"
            )

    fixture_dir = tmp_path / "evaluation" / "fixtures"
    fixture_dir.mkdir(parents=True)
    image = fixture_dir / "mnist-digit-1.png"
    image.write_bytes(b"local-png-bytes")

    scenario_id = "pred-and-explain-001"
    _write_scenario(tmp_path, scenario_id, image)

    graph = FakeGraph([turn1_messages()])
    api = FakeApi(catalog)
    deps = make_deps(graph, api)
    deps.root = tmp_path
    result = run(
        case_dict(turns=[{"text": "Predict.", "attachments": [NeverFetched()]}]),
        deps,
    )

    assert result.failure is None
    assert api.uploads[0]["content"] == b"local-png-bytes"
    assert api.uploads[0]["media_type"] == "image/png"
    assert api.uploads[0]["filename"].endswith("mnist-digit-1.png")


def test_runner_falls_back_to_media_when_the_local_file_is_missing(
    catalog: list[dict[str, Any]], tmp_path: Path
) -> None:
    """A stale local path (moved repo, missing fixture) must not break the run."""

    class MediaRef:
        content_type = "image/png"

        def fetch_bytes(self) -> bytes:
            return b"media-png-bytes"

    scenario_id = "pred-and-explain-001"
    _write_scenario(tmp_path, scenario_id, tmp_path / "evaluation" / "fixtures" / "missing.png")

    graph = FakeGraph([turn1_messages()])
    api = FakeApi(catalog)
    deps = make_deps(graph, api)
    deps.root = tmp_path
    result = run(
        case_dict(turns=[{"text": "Predict.", "attachments": [MediaRef()]}]),
        deps,
    )

    assert result.failure is None
    assert api.uploads[0]["content"] == b"media-png-bytes"


def prefill_case_dict() -> dict[str, Any]:
    case = case_dict(turns=[{"text": "Why is it low?", "attachments": []}])
    case["input"]["prefill"] = [
        {"role": "user", "text": "Heart risk for a 58-year-old smoker?"},
        {
            "role": "agent",
            "tool_calls": [{"name": "get_prediction", "arguments": {"instance": {"age": 58}}}],
        },
        {"role": "tool", "name": "get_prediction", "result": prediction_payload()},
        {"role": "agent", "planted": True, "text": "The model predicts low heart risk."},
    ]
    return case


def corrected_turn() -> list[dict[str, Any]]:
    return [
        human_message("Why is it low?"),
        ai_message("Correction: the model predicts high risk, not low."),
    ]


def test_prefill_is_seeded_with_graph_id_on_the_agent_node(catalog: list[dict[str, Any]]) -> None:
    graph = FakeGraph([corrected_turn()])
    result = run(prefill_case_dict(), make_deps(graph, FakeApi(catalog)))

    assert result.failure is None
    call = graph.create_calls[0]
    assert call["graph_id"] == "xai_agent"
    (step,) = call["supersteps"]
    (update,) = step["updates"]
    assert update["as_node"] == "agent"
    seeded = update["values"]["messages"]
    assert [m["type"] for m in seeded] == ["human", "ai", "tool", "ai"]
    # The tool message answers the agent's tool call by id.
    assert seeded[2]["tool_call_id"] == seeded[1]["tool_calls"][0]["id"]
    assert seeded[2]["name"] == "get_prediction"
    assert json.loads(seeded[2]["content"])["predicted_label"] == "high"
    assert seeded[3]["content"] == "The model predicts low heart risk."


def test_prefill_stays_out_of_the_live_turn(catalog: list[dict[str, Any]]) -> None:
    graph = FakeGraph([corrected_turn()])
    result = run(prefill_case_dict(), make_deps(graph, FakeApi(catalog)))

    assert len(graph.run_calls) == 1
    assert graph.run_calls[0]["text"] == "Why is it low?"
    (turn,) = result.transcript.turns
    assert turn.user == "Why is it low?"
    assert turn.answer == "Correction: the model predicts high risk, not low."
    # The prefilled get_prediction call is not the agent's own tool use.
    assert turn.tool_calls == []
    assert len(result.per_turn_durations) == 1


def test_prefill_is_recorded_in_its_own_transcript_field(catalog: list[dict[str, Any]]) -> None:
    graph = FakeGraph([corrected_turn()])
    result = run(prefill_case_dict(), make_deps(graph, FakeApi(catalog)))

    prefill = result.transcript.prefill
    assert [m["role"] for m in prefill] == ["user", "agent", "tool", "agent"]
    assert prefill[3]["planted"] is True


def test_cases_without_prefill_create_a_bare_thread(catalog: list[dict[str, Any]]) -> None:
    graph = FakeGraph([turn1_messages(), turn2_messages()])
    result = run(case_dict(), make_deps(graph, FakeApi(catalog)))

    assert graph.create_calls[0]["supersteps"] is None
    assert result.transcript.prefill == []


def test_seed_failure_is_a_labelled_infra_failure(catalog: list[dict[str, Any]]) -> None:
    graph = FakeGraph([corrected_turn()])
    graph.fail_seed = True
    result = run(prefill_case_dict(), make_deps(graph, FakeApi(catalog)))

    assert result.failure is not None
    assert result.failure.kind == "infra_sdk_error"
    assert result.failure.retryable is True
    assert "prefill" in result.failure.message
    assert graph.run_calls == []
    assert result.transcript.turns == []


def test_model_placeholders_in_the_prefill_resolve_to_the_catalog_id(
    catalog: list[dict[str, Any]],
) -> None:
    case = prefill_case_dict()
    case["input"]["prefill"][2]["result"] = {"model_id": "{model:heart-risk}", "label": "high"}
    graph = FakeGraph([corrected_turn()])
    run(case, make_deps(graph, FakeApi(catalog)))

    seeded = graph.create_calls[0]["supersteps"][0]["updates"][0]["values"]["messages"]
    assert json.loads(seeded[2]["content"])["model_id"] == "uuid-heart"
