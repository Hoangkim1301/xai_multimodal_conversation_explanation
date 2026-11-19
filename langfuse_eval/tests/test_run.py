"""Offline tests for the run command (plan Task 5): k experiments with provenance.

The Langfuse client and the experiment runner are faked; the task function runs
against faked runner deps so the pinned output shape is asserted end to end.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from langfuse_eval.run import (
    RunOutcome,
    build_run_metadata,
    make_experiment_task,
    parse_dataset_version,
    runner_llm_config,
    start_run,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

ENV_WITH_MODEL = {
    "AGENT_MODEL": "gpt-oss:120b",
    "LLM_BASE_URL": "http://10.0.0.5:8000/v1",
    "LLM_PROVIDER": "openai-compatible",
    "LLM_API_KEY": "sk-secret-do-not-leak",
}


def dataset_item(index: int = 0) -> dict[str, Any]:
    return {
        "id": f"pred-and-explain-{index:03d}",
        "input": {
            "models": [{"alias": "heart-risk", "catalog_name": "heart-risk"}],
            "turns": [{"text": "Predict.", "attachments": []}],
        },
        "expected_output": {},
        "metadata": {
            "suite": "smoke",
            "budgets": {"max_agent_turns": 4, "timeout_seconds": 5.0, "max_tool_calls": 8},
        },
    }


class ExperimentCall:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    @property
    def name(self) -> str:
        return self.payload["name"]


class FakeResult:
    def __init__(self, name: str) -> None:
        self.experiment_url = f"https://langfuse.local/project/simxai-eval/experiments/{name}"

    def format(self) -> str:
        return f"experiment {self.experiment_url}"


class FakeDataset:
    def __init__(self, items: list[Any], recorder: dict[str, Any]) -> None:
        self.items = list(items)
        self._recorder = recorder

    def run_experiment(self, **kwargs: Any) -> FakeResult:
        self._recorder["experiments"].append(kwargs)
        for item in self.items:
            with contextlib.suppress(Exception):
                kwargs["task"](item=item)
        return FakeResult(kwargs["name"])


class FakeLangfuse:
    def __init__(self, items: list[Any]) -> None:
        self.items = items
        self.dataset_calls: list[dict[str, Any]] = []
        self.experiments: list[dict[str, Any]] = []
        self.flush_calls = 0

    def get_dataset(self, name: str, *, version: Any = None, **kwargs: Any) -> FakeDataset:
        self.dataset_calls.append({"name": name, "version": version})
        return FakeDataset(self.items, {"experiments": self.experiments})

    def flush(self) -> None:
        self.flush_calls += 1


# ---------------------------------------------------------------------------
# runner_llm_config: the backend's precedence, without backend imports
# ---------------------------------------------------------------------------


def test_llm_config_reads_the_environment() -> None:
    config = runner_llm_config(ENV_WITH_MODEL)
    assert config is not None
    assert config.agent_model == "gpt-oss:120b"
    assert config.provider == "openai-compatible"
    assert config.base_url == "http://10.0.0.5:8000/v1"


def test_llm_config_prefers_the_saved_setup_file(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    config_dir = data_dir / "config"
    config_dir.mkdir(parents=True)
    (config_dir / "llm.json").write_text(
        json.dumps(
            {
                "provider": "openai-compatible",
                "base_url": "http://gpu-server.internal:8000/v1",
                "api_key": "saved-key",
                "agent_model": "saved-model",
            }
        ),
        encoding="utf-8",
    )
    env = {**ENV_WITH_MODEL, "SIMXAI_DATA_DIR": str(data_dir)}
    config = runner_llm_config(env)
    assert config is not None
    assert config.agent_model == "saved-model"
    assert config.base_url == "http://gpu-server.internal:8000/v1"
    assert config.provider == "openai-compatible"


def test_llm_config_is_none_without_configuration() -> None:
    assert runner_llm_config({}) is None


# ---------------------------------------------------------------------------
# provenance metadata
# ---------------------------------------------------------------------------


def test_run_metadata_carries_provenance_and_no_secrets() -> None:
    config = runner_llm_config(ENV_WITH_MODEL)
    metadata = build_run_metadata(dataset_name="simxai/smoke", dataset_version=None, llm=config)
    assert metadata["dataset"] == "simxai/smoke"
    assert metadata["dataset_version"] is None
    assert metadata["agent"]["llm_name"] == "gpt-oss:120b"
    assert metadata["agent"]["provider"] == "openai-compatible"
    assert metadata["agent"]["base_url_host"] == "10.0.0.5"
    assert metadata["transcript_schema_version"] == 1
    assert metadata["git_commit"] is None or len(metadata["git_commit"]) == 40
    assert metadata["langgraph_version"] is None or isinstance(metadata["langgraph_version"], str)
    assert metadata["langgraph_api_version"] is None or isinstance(
        metadata["langgraph_api_version"], str
    )
    rendered = json.dumps(metadata)
    assert "sk-secret-do-not-leak" not in rendered
    assert "api_key" not in rendered


def test_run_metadata_pins_the_dataset_version() -> None:
    config = runner_llm_config(ENV_WITH_MODEL)
    metadata = build_run_metadata(
        dataset_name="simxai/smoke", dataset_version="2026-11-10T09:30:00+00:00", llm=config
    )
    assert metadata["dataset_version"] == "2026-11-10T09:30:00+00:00"


def test_parse_dataset_version_accepts_naive_and_aware_timestamps() -> None:
    parsed = parse_dataset_version("2026-11-10T09:30:00")
    assert parsed is not None
    assert parsed.tzinfo is not None
    assert parsed.isoformat() == "2026-11-10T09:30:00+00:00"
    parsed = parse_dataset_version("2026-11-10T09:30:00+02:00")
    assert parsed is not None
    assert parsed.isoformat() == "2026-11-10T07:30:00+00:00"


# ---------------------------------------------------------------------------
# start_run: k experiments
# ---------------------------------------------------------------------------


def test_repeat_issues_k_experiments_with_the_same_dataset_pin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key, value in ENV_WITH_MODEL.items():
        monkeypatch.setenv(key, value)
    client = FakeLangfuse([dataset_item(0), dataset_item(1)])
    outcomes = start_run(
        dataset_name="simxai/smoke",
        dataset_version="2026-11-10T09:30:00+00:00",
        repeat=3,
        client=client,
        task=lambda **kwargs: {},
    )
    assert len(outcomes) == 3
    assert [outcome.name for outcome in outcomes] == [
        outcomes[0].name,
        outcomes[1].name,
        outcomes[2].name,
    ]
    assert all(outcome.name.endswith(f"__r{index + 1}") for index, outcome in enumerate(outcomes))
    assert len(client.dataset_calls) == 1
    assert client.dataset_calls[0]["name"] == "simxai/smoke"
    assert client.dataset_calls[0]["version"] is not None
    for call in client.experiments:
        assert call["max_concurrency"] == 1
        assert call["metadata"]["dataset_version"] == "2026-11-10T09:30:00+00:00"


def test_run_names_embed_the_current_model_name(monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in ENV_WITH_MODEL.items():
        monkeypatch.setenv(key, value)
    client = FakeLangfuse([dataset_item(0)])
    outcomes = start_run(
        dataset_name="simxai/smoke", repeat=1, client=client, task=lambda **kwargs: {}
    )
    assert outcomes[0].name.startswith("gpt-oss:120b__")


def test_version_argument_pins_the_dataset(monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in ENV_WITH_MODEL.items():
        monkeypatch.setenv(key, value)
    client = FakeLangfuse([dataset_item(0)])
    start_run(
        dataset_name="simxai/smoke",
        dataset_version="2026-11-10T09:30:00+00:00",
        client=client,
        task=lambda **kwargs: {},
    )
    version = client.dataset_calls[0]["version"]
    assert version.isoformat() == "2026-11-10T09:30:00+00:00"


def test_limit_slices_the_dataset_items(monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in ENV_WITH_MODEL.items():
        monkeypatch.setenv(key, value)
    client = FakeLangfuse([dataset_item(0), dataset_item(1), dataset_item(2)])
    seen: list[Any] = []

    def task(**kwargs: Any) -> dict[str, Any]:
        seen.append(kwargs["item"])
        return {}

    start_run(dataset_name="simxai/smoke", repeat=1, limit=2, client=client, task=task)
    assert len(seen) == 2
    assert client.dataset_calls[0]["version"] is None


def test_missing_llm_configuration_fails_clearly() -> None:
    client = FakeLangfuse([dataset_item(0)])
    with pytest.raises(RuntimeError, match="LLM configuration"):
        start_run(dataset_name="simxai/smoke", client=client, task=lambda **kwargs: {})


def test_outcomes_expose_the_experiment_url(monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in ENV_WITH_MODEL.items():
        monkeypatch.setenv(key, value)
    client = FakeLangfuse([dataset_item(0)])
    outcomes = start_run(
        dataset_name="simxai/smoke", repeat=1, client=client, task=lambda **kwargs: {}
    )
    assert isinstance(outcomes[0], RunOutcome)
    assert outcomes[0].experiment_url.startswith("https://langfuse.local/")
    assert outcomes[0].result.format().startswith("experiment https://")


# ---------------------------------------------------------------------------
# the experiment task: pinned output shape and child observations
# ---------------------------------------------------------------------------


class FakeObservations:
    def __init__(self) -> None:
        self.spans: list[dict[str, Any]] = []

    @contextmanager
    def span(self, *, name: str, as_type: str = "span", input: Any = None, output: Any = None):
        self.spans.append({"name": name, "as_type": as_type, "input": input, "output": output})
        yield None


def _graph_script() -> list[list[dict[str, Any]]]:
    return [
        [
            {"type": "human", "content": "Predict."},
            {
                "type": "ai",
                "content": "",
                "tool_calls": [
                    {
                        "name": "get_prediction",
                        "args": {"model_id": "heart-risk", "instance": {"age": 58}},
                        "id": "call_1",
                    }
                ],
                "additional_kwargs": {"metadata": {"llm_name": "gpt-oss:120b"}},
            },
            {
                "type": "tool",
                "tool_call_id": "call_1",
                "name": "get_prediction",
                "content": json.dumps(
                    {
                        "prediction": "high",
                        "model_used": {"model_id": "heart-risk", "name": "heart-risk"},
                    }
                ),
            },
            {
                "type": "ai",
                "content": "The model predicts high risk.",
                "additional_kwargs": {"metadata": {"llm_name": "gpt-oss:120b"}},
            },
        ]
    ]


def _deps():
    from langfuse_eval.api_client import RunnerClient
    from langfuse_eval.runner import RunnerDeps

    from tests.test_runner import FakeApi, FakeGraph

    graph = FakeGraph(_graph_script())
    api = FakeApi([{"model_id": "uuid-heart", "name": "heart-risk", "modality": "tabular"}])
    return RunnerDeps(api=RunnerClient(api=api, graph=graph)), graph, api


def test_experiment_task_returns_the_pinned_payload_shape() -> None:
    deps, graph, api = _deps()
    task = make_experiment_task(deps=deps)
    output = asyncio.run(task(item=dataset_item()))

    assert set(output) >= {
        "transcript",
        "failure",
        "per_turn_durations",
        "model_aliases",
        "resolved_models",
    }
    payload = json.dumps(output)
    assert '"failure": null' in payload
    assert payload  # JSON-serializable end to end
    assert output["transcript"]["schema_version"] == 1
    assert output["transcript"]["turns"][0]["user"] == "Predict."
    assert output["model_aliases"] == {"heart-risk": "uuid-heart"}
    assert graph.created == 1
    assert api.deleted_instances == ["thread-1"]


def test_experiment_task_records_child_observations() -> None:
    deps, graph, api = _deps()
    observations = FakeObservations()
    task = make_experiment_task(deps=deps, observations=observations)
    output = asyncio.run(task(item=dataset_item()))

    assert [span["name"] for span in observations.spans] == ["turn-1", "get_prediction"]
    assert observations.spans[0]["as_type"] == "span"
    assert observations.spans[1]["as_type"] == "tool"
    assert observations.spans[1]["output"]["prediction"] == "high"
    assert observations.spans[1]["input"] == {"model_id": "heart-risk", "instance": {"age": 58}}
    assert output["transcript"]["turns"][0]["tool_calls"][0]["result"]["prediction"] == "high"


def test_start_run_flushes_the_client_after_the_experiments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key, value in ENV_WITH_MODEL.items():
        monkeypatch.setenv(key, value)
    client = FakeLangfuse([dataset_item(0)])
    start_run(dataset_name="simxai/smoke", repeat=2, client=client, task=lambda **kwargs: {})
    assert client.flush_calls == 1


def test_dead_root_span_code_is_removed() -> None:
    """The task return value is the root output; the old root update was overwritten."""
    import inspect

    from langfuse_eval import run

    source = inspect.getsource(run)
    assert "compact_transcript" not in source
    assert "update_root" not in source


def test_media_payloads_are_removed_from_task_output() -> None:
    from langfuse_eval.run import MEDIA_OMITTED, neutralize_media

    payload = "A" * 300
    value = {
        "result": {"overlay": "data:image/png;base64," + payload, "label": "1"},
        "steps": [{"b64": payload}],
    }
    cleaned = neutralize_media(value)
    assert cleaned["result"]["overlay"] == MEDIA_OMITTED
    assert cleaned["result"]["label"] == "1"
    assert cleaned["steps"][0]["b64"] == MEDIA_OMITTED


def test_short_text_is_kept() -> None:
    from langfuse_eval.run import neutralize_media

    assert neutralize_media({"answer": "The model predicts low risk."}) == {
        "answer": "The model predicts low risk."
    }


def test_task_output_neutralizes_a_media_payload_from_a_tool_result() -> None:
    """The judge reads the root output; an image payload in a tool result must not survive."""
    from langfuse_eval.api_client import RunnerClient
    from langfuse_eval.run import MEDIA_OMITTED, make_experiment_task
    from langfuse_eval.runner import RunnerDeps

    from tests.test_runner import FakeApi, FakeGraph

    script = [
        [
            {"type": "human", "content": "Predict."},
            {
                "type": "ai",
                "content": "",
                "tool_calls": [
                    {
                        "name": "get_prediction",
                        "args": {"model_id": "heart-risk", "instance": {"age": 58}},
                        "id": "call_1",
                    }
                ],
                "additional_kwargs": {"metadata": {"llm_name": "gpt-oss:120b"}},
            },
            {
                "type": "tool",
                "tool_call_id": "call_1",
                "name": "get_prediction",
                "content": json.dumps(
                    {"prediction": "high", "overlay": "data:image/png;base64," + "A" * 300}
                ),
            },
            {
                "type": "ai",
                "content": "The model predicts high risk.",
                "additional_kwargs": {"metadata": {"llm_name": "gpt-oss:120b"}},
            },
        ]
    ]
    graph = FakeGraph(script)
    api = FakeApi([{"model_id": "uuid-heart", "name": "heart-risk", "modality": "tabular"}])
    deps = RunnerDeps(api=RunnerClient(api=api, graph=graph))
    task = make_experiment_task(deps=deps)
    output = asyncio.run(task(item=dataset_item()))

    rendered = json.dumps(output)
    assert "A" * 300 not in rendered
    assert MEDIA_OMITTED in rendered
