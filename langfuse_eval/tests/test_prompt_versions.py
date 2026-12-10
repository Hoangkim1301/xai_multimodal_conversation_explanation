"""Prompt-version comparison: labelled push, the run context and the variant run name."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from langfuse_eval import cli
from langfuse_eval.api_client import RunnerClient
from langfuse_eval.prompt_versions import (
    PROMPT_NAME,
    PromptPushError,
    push_prompt,
    read_prompt_file,
    validate_label,
)
from langfuse_eval.report import group_runs_by_model
from langfuse_eval.run import build_run_metadata, start_run

from .test_run import ENV_WITH_MODEL, FakeLangfuse, dataset_item

SIMPLE_PROMPT = Path(__file__).resolve().parents[1] / "prompts" / "system-prompt-simple.md"


def test_simple_prompt_file_is_pushable_plain_and_shorter_than_the_local_prompt() -> None:
    text = read_prompt_file(SIMPLE_PROMPT)
    assert text.rstrip().endswith("{{model_catalog}}")
    assert "not a technical expert" in text
    # The comparison only makes sense if the candidate is clearly smaller than production.
    backend_prompts = Path(__file__).resolve().parents[2] / "backend/src/config/prompts.py"
    source = backend_prompts.read_text(encoding="utf-8")
    start = source.index('SYSTEM_PROMPT = """') + len('SYSTEM_PROMPT = """')
    production = source[start : source.index('"""', start)]
    assert len(text) < 0.7 * len(production)


class FakeLangfusePrompts:
    def __init__(self) -> None:
        self.created: list[dict[str, Any]] = []

    def create_prompt(self, **kwargs: Any) -> Any:
        self.created.append(kwargs)
        return SimpleNamespace(version=7)


class RecordingStreams:
    def __init__(self) -> None:
        self.contexts: list[dict[str, Any]] = []

    def stream(self, thread_id: str, assistant_id: str, **kwargs: Any) -> str:
        self.contexts.append(kwargs["context"])
        return "stream"


def runner_client(prompt_label: str | None) -> tuple[RunnerClient, RecordingStreams]:
    streams = RecordingStreams()
    graph = SimpleNamespace(runs=streams)
    return RunnerClient(api=None, graph=graph, prompt_label=prompt_label), streams


def test_push_creates_a_version_with_only_the_given_label(tmp_path: Path) -> None:
    client = FakeLangfusePrompts()
    path = tmp_path / "p.md"
    path.write_text("Be short.\n{{model_catalog}}\n", encoding="utf-8")
    pushed = push_prompt(client, path, "short", commit_message="trim")
    assert pushed.version == 7 and pushed.label == "short"
    call = client.created[0]
    assert call["name"] == PROMPT_NAME
    assert call["labels"] == ["short"]
    assert call["type"] == "text"
    assert call["commit_message"] == "trim"
    assert call["prompt"] == "Be short.\n{{model_catalog}}"


@pytest.mark.parametrize("label", ["", "a b", "x__y", "latest", "production", "-x"])
def test_unsafe_labels_are_refused(label: str) -> None:
    with pytest.raises(PromptPushError):
        validate_label(label)


def test_production_needs_an_explicit_opt_in() -> None:
    assert validate_label("production", allow_production=True) == "production"


def test_prompt_without_catalog_slot_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "p.md"
    path.write_text("No slot here.", encoding="utf-8")
    with pytest.raises(PromptPushError, match="model_catalog"):
        read_prompt_file(path)


def test_run_context_carries_the_prompt_label_only_when_set() -> None:
    client, streams = runner_client("short")
    client.runs_stream("t1", "hi", available_model_ids=["m"])
    assert streams.contexts == [
        {"thread_id": "t1", "available_model_ids": ["m"], "prompt_label": "short"}
    ]
    client, streams = runner_client(None)
    client.runs_stream("t1", "hi")
    assert streams.contexts == [{"thread_id": "t1"}]


def test_run_name_and_metadata_carry_the_prompt_variant(monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in ENV_WITH_MODEL.items():
        monkeypatch.setenv(key, value)
    client = FakeLangfuse([dataset_item(0)])
    outcomes = start_run(
        dataset_name="simxai/smoke",
        client=client,
        task=lambda **kwargs: {},
        prompt_label="short",
    )
    assert outcomes[0].name.startswith("gpt-oss:120b@short__")
    assert client.experiments[0]["metadata"]["prompt_label"] == "short"
    # report groups runs by everything before the stamp, so each prompt is its own column.
    names = ["m@short__20261201-010000__r1", "m@production__20261201-020000__r1"]
    assert sorted(group_runs_by_model(names)) == ["m@production", "m@short"]


def test_default_run_is_labelled_production(monkeypatch: pytest.MonkeyPatch) -> None:
    metadata = build_run_metadata(dataset_name="d", dataset_version=None, llm=None)
    assert metadata["prompt_label"] == "production"


def test_bad_prompt_label_is_refused_before_any_run() -> None:
    with pytest.raises(ValueError, match="prompt label"):
        start_run(dataset_name="d", prompt_label="a__b", client=object(), task=lambda **kw: {})


def test_cli_registers_prompt_flags() -> None:
    parser = cli.build_parser()
    run_args = parser.parse_args(["run", "--dataset", "d", "--prompt-label", "short"])
    assert run_args.prompt_label == "short"
    push_args = parser.parse_args(["prompt-push", "f.md", "--label", "short"])
    assert push_args.label == "short" and push_args.allow_production is False
