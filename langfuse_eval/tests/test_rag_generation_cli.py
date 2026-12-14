"""CLI wiring of the generation scores: the run flags and the rag-generation sync command."""

from __future__ import annotations

import argparse

import pytest

from langfuse_eval import cli


def _run_args(**overrides) -> argparse.Namespace:
    base = dict(
        dataset="simxai/rag-generation",
        version=None,
        repeat=1,
        limit=None,
        ids=None,
        inprocess_judge=False,
        generation=False,
        generation_ragas=False,
        generation_only=False,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


@pytest.fixture
def captured_start_run(monkeypatch: pytest.MonkeyPatch) -> dict:
    import langfuse_eval.run as run_module

    captured: dict = {}

    def fake_start_run(**kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setattr(run_module, "start_run", fake_start_run)
    return captured


def test_generation_only_leaves_out_the_simxai_case_scores(captured_start_run) -> None:
    assert cli._run_run(_run_args(generation=True, generation_only=True)) == 0
    assert len(captured_start_run["evaluators"]) == 1  # the deterministic item evaluator only
    assert len(captured_start_run["run_evaluators"]) == 1  # the generation run means only


def test_generation_only_without_a_generation_flag_scores_nothing(captured_start_run) -> None:
    assert cli._run_run(_run_args(generation_only=True)) == 0
    assert captured_start_run["evaluators"] == []
    assert captured_start_run["run_evaluators"] == []


def test_generation_ragas_adds_the_passage_grounded_scores(
    monkeypatch: pytest.MonkeyPatch, captured_start_run
) -> None:
    import langfuse_eval.rag_generation.ragas_scores as ragas_scores

    marker = object()
    monkeypatch.setattr(
        ragas_scores, "make_generation_ragas_item_evaluator", lambda **kwargs: marker
    )
    assert cli._run_run(_run_args(generation_ragas=True, generation_only=True)) == 0
    assert marker in captured_start_run["evaluators"]
    assert len(captured_start_run["evaluators"]) == 2  # generation + ragas


def test_the_default_run_is_unchanged_without_generation_flags(captured_start_run) -> None:
    assert cli._run_run(_run_args(dataset="simxai/smoke")) == 0
    assert len(captured_start_run["evaluators"]) == 1  # item evaluator; judges need their own flags
    assert len(captured_start_run["run_evaluators"]) == 1


def test_rag_generation_sync_is_registered_with_the_fixture_by_default() -> None:
    from langfuse_eval.rag_generation.questions import FIXTURE_QUESTIONS

    args = cli.build_parser().parse_args(["rag-generation", "sync"])
    assert args.questions == FIXTURE_QUESTIONS
    assert args.handler is cli._run_rag_generation_sync
