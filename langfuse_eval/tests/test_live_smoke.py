"""Live smoke test: one case end-to-end against the running SIMXAI app (plan Task 7).

Opt-in via ``SIMXAI_RUN_LIVE_SMOKE``; skipped otherwise. Requires the live
stack (Langfuse :3000, FastAPI :8001, LangGraph :8123), a configured LLM
endpoint and the ``heart-risk`` model in the catalog.

The smoke creates (or reuses) the probe dataset ``simxai/_live-smoke`` with one
item — the converted Plan 2 case ``standard-text-prediction-010`` (file
``010-standard-text-prediction.yaml``; review finding 17: the id, not the file
name, identifies the case) — runs one experiment over it through the real SSE
path, records the code scores as item evaluations and the pass rates as
run-level scores, and asserts the transcript's ``llm_name`` matches the
configured model (proving the metadata path works live).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(
    os.environ.get("SIMXAI_RUN_LIVE_SMOKE") != "1",
    reason="live smoke requires SIMXAI_RUN_LIVE_SMOKE=1 and the running stack",
)

DATASET_NAME = "simxai/smoke"
SCENARIO_ID = "standard-text-prediction-010"


def _load_langfuse_env() -> None:
    """Load ``langfuse/.env`` when the credentials are not in the environment.

    The stack's bootstrap writes ``LANGFUSE_INIT_PROJECT_PUBLIC_KEY``/``SECRET_KEY``
    into ``langfuse/.env``; the client variables are derived from them. The file
    stays git-ignored; values are only put into ``os.environ``, never printed.
    """
    if os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"):
        return
    env_path = REPO_ROOT / "langfuse" / ".env"
    if not env_path.is_file():
        return
    values: dict[str, str] = {}
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip().strip('"').strip("'")
    pairs = {
        "LANGFUSE_PUBLIC_KEY": values.get("LANGFUSE_INIT_PROJECT_PUBLIC_KEY", ""),
        "LANGFUSE_SECRET_KEY": values.get("LANGFUSE_INIT_PROJECT_SECRET_KEY", ""),
        "LANGFUSE_HOST": values.get("LANGFUSE_HOST", "") or "http://localhost:3000",
    }
    for key, value in pairs.items():
        if value and not os.environ.get(key):
            os.environ[key] = value


def _sync_llm_config_from_backend() -> None:
    """Derive the runner LLM config from the live backend's setup status.

    ``GET /setup/status`` returns the configured provider, base URL and model
    without the API key; the runner only needs the model name (run names and
    the ``llm_name`` comparison), so the smoke syncs those env vars instead of
    requiring them in the shell.
    """
    import httpx

    response = httpx.get("http://localhost:8001/setup/status", timeout=5.0)
    response.raise_for_status()
    payload = response.json()
    if not payload.get("configured"):
        pytest.fail("the live backend reports no configured LLM connection")
    for env_key, status_key in (
        ("AGENT_MODEL", "agent_model"),
        ("LLM_BASE_URL", "base_url"),
        ("LLM_PROVIDER", "provider"),
    ):
        value = payload.get(status_key)
        if value and not os.environ.get(env_key):
            os.environ[env_key] = str(value)


def _live_stack_ready() -> bool:
    import httpx

    try:
        response = httpx.get("http://localhost:8001/models", timeout=5.0)
        response.raise_for_status()
    except Exception:  # noqa: BLE001 - the skip reason explains it
        return False
    return True


def _smoke_dataset(client: Any) -> Any:
    """The pushed smoke dataset sliced to the smoke case.

    The scenario already exists as a pushed dataset item (item ids are unique
    per project across datasets), so the smoke reuses ``simxai/smoke`` and
    slices the client to that one item (the SDK captures ``items`` at call
    time). The smoke never creates, replaces or deletes dataset items.
    """
    from langfuse_eval.push import DATASET_PREFIX

    dataset = client.get_dataset(f"{DATASET_PREFIX}smoke")
    items = [item for item in dataset.items if getattr(item, "id", "") == SCENARIO_ID]
    if not items:
        pytest.fail(f"{SCENARIO_ID} is missing from {DATASET_PREFIX}smoke; push it first")
    dataset.items = items
    return dataset


def test_live_smoke_end_to_end() -> None:
    _load_langfuse_env()
    _sync_llm_config_from_backend()
    if not _live_stack_ready():
        pytest.fail(
            "the live stack is not reachable on :8001; start it with scripts/start-system.ps1"
        )

    from langfuse_eval.langfuse_client import get_client
    from langfuse_eval.run import default_deps, runner_llm_config, start_run
    from langfuse_eval.run_evaluators import make_item_evaluator, make_run_evaluator

    client = get_client()
    _smoke_dataset(client)

    class SlicedClient:
        """get_dataset returns the smoke dataset pre-sliced to the smoke item."""

        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def get_dataset(self, name: str, *, version: Any = None, **kwargs: Any) -> Any:
            assert name == DATASET_NAME
            return self._smoke

    smoke = _smoke_dataset(client)
    sliced = SlicedClient(client)
    sliced._smoke = smoke

    # Optional: SIMXAI_PROMPT_LABEL=short|simple|... runs the smoke on that Langfuse prompt version.
    prompt_label = os.environ.get("SIMXAI_PROMPT_LABEL", "").strip() or None
    outcomes = start_run(
        dataset_name=DATASET_NAME,
        repeat=1,
        deps=default_deps(prompt_label=prompt_label),
        prompt_label=prompt_label,
        client=sliced,
        evaluators=[make_item_evaluator()],
        run_evaluators=[make_run_evaluator()],
    )
    assert len(outcomes) == 1
    outcome = outcomes[0]
    print(f"LIVE-SMOKE experiment URL: {outcome.experiment_url}")

    item_results = outcome.result.item_results
    assert len(item_results) == 1
    output = item_results[0].output
    assert output is not None
    transcript = output["transcript"]
    assert transcript["turns"], "the live run produced no transcript turns"

    configured = runner_llm_config()
    assert configured is not None
    recorded = [turn.get("llm_name") for turn in transcript["turns"]]
    assert recorded and recorded[-1] == configured.agent_model, (
        f"llm_name {recorded} does not match the configured model {configured.agent_model!r}"
    )
    assert transcript["turns"][0]["ended"] == "ok"
    assert output["failure"] is None

    evaluations = item_results[0].evaluations
    names = {row.name for row in evaluations}
    assert "single_model_per_turn" in names
    assert "final_answer_present" in names
    assert all(row.value is not None for row in evaluations)

    run_evaluations = outcome.result.run_evaluations
    run_evaluation_names = {row.name for row in run_evaluations}
    assert "pass_rate" in run_evaluation_names
    assert all(row.value is not None for row in run_evaluations)
    json.dumps([{"name": row.name, "value": row.value} for row in run_evaluations])


def test_live_prefill_seeding() -> None:
    """A self-correction case seeds its prefill and the real agent answers the live turn.

    Needs no Langfuse project: it loads the local scenario file and runs the case through the
    real runner. It notices a server change that rejects seeded history (graph id, ``agent``
    node, state shape).
    """
    import asyncio

    from langfuse_eval.run import default_deps
    from langfuse_eval.runner import run_case
    from langfuse_eval.scenario import load_converted_scenario

    _sync_llm_config_from_backend()
    if not _live_stack_ready():
        pytest.fail(
            "the live stack is not reachable on :8001; start it with scripts/start-system.ps1"
        )
    case = load_converted_scenario(REPO_ROOT / "langfuse_eval" / "scenarios", "self-correction-565")
    result = asyncio.run(run_case(case.model_dump(mode="json"), deps=default_deps()))

    assert result.failure is None, result.failure
    assert [m["role"] for m in result.transcript.prefill][:2] == ["user", "agent"]
    assert len(result.transcript.turns) == 1, "only the live turn is a turn"
    (turn,) = result.transcript.turns
    assert turn.user == "Why is it low?"
    assert turn.answer.strip(), "the agent gave no reply to the live turn"
