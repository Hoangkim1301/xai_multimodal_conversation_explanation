"""CLI wiring for the ``run`` command."""

from __future__ import annotations

import argparse

import pytest

from langfuse_eval import cli


def test_run_command_attaches_the_item_and_run_evaluators(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A CLI run without evaluators would start experiments that score nothing."""
    import langfuse_eval.run as run_module

    captured: dict[str, object] = {}

    def fake_start_run(**kwargs: object) -> list[object]:
        captured.update(kwargs)
        return []

    monkeypatch.setattr(run_module, "start_run", fake_start_run)
    args = argparse.Namespace(dataset="simxai/smoke", version=None, repeat=1, limit=None)

    assert cli._run_run(args) == 0
    assert len(captured["evaluators"]) == 1
    assert len(captured["run_evaluators"]) == 1
