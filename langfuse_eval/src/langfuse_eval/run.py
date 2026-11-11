"""The ``run`` command: k experiments over a pinned Langfuse dataset.

Per repetition the runner starts one ``run_experiment`` named
``{llm}__{date}__r{i}`` with ``max_concurrency=1`` (the catalog's active model
and the in-memory threads are shared state) and run-level provenance metadata.
The experiment task wraps :func:`langfuse_eval.runner.run_case`, records one
child span per turn and per tool call, and returns the pinned payload shape so
the run-level evaluators (Task 7) can read ``failure``.

The LLM configuration follows the backend's precedence
(``backend/src/config/runtime_config.py::llm_config``): the saved setup file
``$SIMXAI_DATA_DIR/config/llm.json`` first, then the ``LLM_*``/``AGENT_MODEL``
environment variables. The runner never prints or stores the API key; only the
base URL host is recorded.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from langfuse_eval.runner import RunnerDeps

REPO_ROOT = Path(__file__).resolve().parents[3]
SETUP_FILE_NAME = "llm.json"


# ---------------------------------------------------------------------------
# LLM configuration with the backend's precedence
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RunnerLLMConfig:
    """The agent's LLM connection as the runner sees it (never the API key)."""

    provider: str
    base_url: str
    agent_model: str


def runner_llm_config(env: Mapping[str, str] | None = None) -> RunnerLLMConfig | None:
    """Saved setup file first, then the environment; ``None`` when unset."""
    environ = os.environ if env is None else env
    data_dir = environ.get("SIMXAI_DATA_DIR", "").strip()
    if data_dir:
        path = Path(data_dir) / "config" / SETUP_FILE_NAME
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            payload = None
        if isinstance(payload, Mapping):
            agent_model = payload.get("agent_model")
            if isinstance(agent_model, str) and agent_model.strip():
                return RunnerLLMConfig(
                    provider=str(payload.get("provider", "")).strip(),
                    base_url=str(payload.get("base_url", "")).strip(),
                    agent_model=agent_model.strip(),
                )
    agent_model = environ.get("AGENT_MODEL", "").strip()
    base_url = environ.get("LLM_BASE_URL", "").strip()
    if agent_model and base_url:
        return RunnerLLMConfig(
            provider=environ.get("LLM_PROVIDER", "openai-compatible").strip().lower(),
            base_url=base_url,
            agent_model=agent_model,
        )
    return None


# ---------------------------------------------------------------------------
# Provenance metadata
# ---------------------------------------------------------------------------


def _git_commit() -> str | None:
    git = shutil.which("git")
    if git is None:
        return None
    try:
        completed = subprocess.run(  # noqa: S603 - the resolved git binary, fixed arguments
            [git, "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    commit = completed.stdout.strip()
    return commit or None


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def build_run_metadata(
    *,
    dataset_name: str,
    dataset_version: str | None,
    llm: RunnerLLMConfig | None,
) -> dict[str, Any]:
    """Run-level provenance: dataset pin, git commit, agent snapshot, versions."""
    host = urlparse(llm.base_url).hostname if llm and llm.base_url else None
    return {
        "dataset": dataset_name,
        "dataset_version": dataset_version,
        "git_commit": _git_commit(),
        "agent": {
            "llm_name": llm.agent_model if llm else None,
            "provider": llm.provider if llm else None,
            "base_url_host": host,
        },
        "langgraph_version": _package_version("langgraph"),
        "langgraph_api_version": _package_version("langgraph-api"),
        "transcript_schema_version": 1,
    }


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------


class ObservationSink:
    """Child-observation recorder; the default sink is a no-op."""

    @contextmanager
    def span(self, *, name: str, as_type: str = "span", input: Any = None, output: Any = None):
        yield None

    def update_root(self, *, input: Any = None, output: Any = None) -> None:
        pass


NULL_OBSERVATIONS = ObservationSink()


class LangfuseObservations(ObservationSink):
    """Adapter over the Langfuse SDK's current-observation API."""

    def __init__(self, client: Any) -> None:
        self._client = client

    @contextmanager
    def span(self, *, name: str, as_type: str = "span", input: Any = None, output: Any = None):
        with self._client.start_as_current_observation(
            as_type=as_type, name=name, input=input, output=output
        ) as span:
            yield span

    def update_root(self, *, input: Any = None, output: Any = None) -> None:
        self._client.update_current_span(input=input, output=output)


def compact_transcript(transcript: Any) -> dict[str, Any]:
    """Reduced transcript for the root span: verdict-relevant fields only.

    Tool arguments and results are omitted entirely (image instances carry
    base64 payloads); turns keep the user text, ending, model name, answer and
    per-call name/routed model/error kind.
    """
    return {
        "schema_version": transcript.schema_version,
        "turns": [
            {
                "user": turn.user,
                "ended": turn.ended,
                "llm_name": turn.llm_name,
                "answer": turn.answer,
                "model_id_mismatch": turn.model_id_mismatch,
                "tool_calls": [
                    {
                        "name": record.name,
                        "routed_model_id": record.routed_model_id,
                        "error_kind": record.error_kind,
                    }
                    for record in turn.tool_calls
                ],
            }
            for turn in transcript.turns
        ],
    }


# ---------------------------------------------------------------------------
# Default collaborators
# ---------------------------------------------------------------------------


def default_deps(
    *,
    api_base_url: str = "http://localhost:8001",
    graph_url: str = "http://localhost:8123",
) -> RunnerDeps:
    """Production collaborators: FastAPI on :8001, LangGraph dev on :8123."""
    from langgraph_sdk import get_client

    from langfuse_eval.api_client import FastApiClient, RunnerClient

    graph = get_client(url=graph_url)
    return RunnerDeps(api=RunnerClient(api=FastApiClient(base_url=api_base_url), graph=graph))


# ---------------------------------------------------------------------------
# The experiment task
# ---------------------------------------------------------------------------


def _tool_span_output(record: Any) -> Any:
    if record.result is not None:
        return record.result
    return record.error


def run_experiment_task(
    item: Any,
    *,
    deps: RunnerDeps | None = None,
    observations: ObservationSink | None = None,
) -> dict[str, Any]:
    """Blocking variant of the experiment task for direct calls and tests."""
    deps = deps if deps is not None else default_deps()
    observations = observations if observations is not None else NULL_OBSERVATIONS
    result = asyncio.run(_run_item(item, deps=deps, observations=observations))
    return result.model_dump(mode="json")


async def _run_item(
    item: Any, *, deps: RunnerDeps | None, observations: ObservationSink | None
) -> Any:
    from langfuse_eval.runner import run_case

    deps = deps if deps is not None else default_deps()
    observations = observations if observations is not None else NULL_OBSERVATIONS
    result = await run_case(item, deps=deps)
    turns = result.transcript.turns
    question = turns[0].user if turns else ""
    final_answer = turns[-1].answer if turns else ""
    # The root span carries question and compact transcript so managed
    # evaluators (Plan 4) can judge answer quality against the trajectory.
    observations.update_root(
        input=question,
        output={
            "question": question,
            "final_answer": final_answer,
            "compact_transcript": compact_transcript(result.transcript),
        },
    )
    for turn_index, turn in enumerate(turns, start=1):
        with observations.span(
            name=f"turn-{turn_index}", as_type="span", input=turn.user, output=turn.answer
        ):
            for record in turn.tool_calls:
                with observations.span(
                    name=record.name,
                    as_type="tool",
                    input=record.args,
                    output=_tool_span_output(record),
                ):
                    pass
    return result


def make_experiment_task(
    *,
    deps: RunnerDeps | None = None,
    observations: ObservationSink | None = None,
) -> Any:
    """The callable handed to ``dataset.run_experiment(task=...)``.

    The task is async: the SDK awaits it inside its own event loop, which keeps
    the Langfuse observation context (OTel) alive so the child spans attach to
    the item's trace instead of a detached one.
    """

    async def task(*, item: Any, **kwargs: Any) -> dict[str, Any]:
        result = await _run_item(item, deps=deps, observations=observations)
        return result.model_dump(mode="json")

    return task


# ---------------------------------------------------------------------------
# The run command
# ---------------------------------------------------------------------------


@dataclass
class RunOutcome:
    """One started experiment: its name, URL and SDK result."""

    name: str
    experiment_url: str | None
    result: Any


def parse_dataset_version(value: str | None) -> datetime | None:
    """Parse the CLI's ISO timestamp into a timezone-aware UTC datetime."""
    if value is None:
        return None
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def start_run(
    *,
    dataset_name: str,
    dataset_version: str | None = None,
    repeat: int = 1,
    limit: int | None = None,
    deps: RunnerDeps | None = None,
    client: Any | None = None,
    task: Any | None = None,
    evaluators: Sequence[Any] | None = None,
    run_evaluators: Sequence[Any] | None = None,
) -> list[RunOutcome]:
    """Start ``repeat`` experiments over the pinned dataset; one per repetition.

    The dataset is fetched once (pinning the version when given) and sliced to
    ``limit`` items for smoke runs. Each experiment uses ``max_concurrency=1``
    and carries the provenance metadata.
    """
    if client is None:
        from langfuse_eval.langfuse_client import get_client

        client = get_client()
    version = parse_dataset_version(dataset_version)
    dataset = client.get_dataset(dataset_name, version=version)
    if limit is not None:
        # run_experiment captures ``items`` at call time (DatasetClient passes
        # ``data=self.items``), so the smoke-run slice happens on the client.
        dataset.items = list(dataset.items)[:limit]
    llm = runner_llm_config()
    if llm is None:
        raise RuntimeError(
            "LLM configuration is missing: set AGENT_MODEL and LLM_BASE_URL "
            "(or SIMXAI_DATA_DIR with a saved setup file) before starting a run."
        )
    metadata = build_run_metadata(
        dataset_name=dataset_name, dataset_version=dataset_version, llm=llm
    )
    # Experiment ids derive from the run name, so a same-named rerun would merge into
    # the earlier experiment (verified 2026-11-11). The time keeps names unique per start.
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    experiment_task = task if task is not None else make_experiment_task(deps=deps)
    outcomes: list[RunOutcome] = []
    for repetition in range(1, repeat + 1):
        name = f"{llm.agent_model}__{stamp}__r{repetition}"
        result = dataset.run_experiment(
            name=name,
            run_name=name,
            description="SIMXAI conversational XAI evaluation (Plan 3 runner)",
            task=experiment_task,
            evaluators=list(evaluators or []),
            run_evaluators=list(run_evaluators or []),
            max_concurrency=1,
            metadata=metadata,
        )
        outcomes.append(RunOutcome(name=name, experiment_url=result.experiment_url, result=result))
    # Scores are exported in the background; flush before a CLI process exits so the
    # last batch is not lost.
    flush = getattr(client, "flush", None)
    if callable(flush):
        flush()
    return outcomes
