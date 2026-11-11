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


def test_report_command_is_registered() -> None:
    from langfuse_eval.report import HARD_SCORES

    parser = cli.build_parser()
    args = parser.parse_args(["report", "--runs", "a__20261111-010000__r1"])
    assert args.runs == ["a__20261111-010000__r1"]
    assert args.hard is None
    assert HARD_SCORES


def test_scores_for_items_keep_the_latest_value_per_name() -> None:
    """Re-runs leave several scores per name; the newest update wins."""
    from datetime import UTC, datetime
    from types import SimpleNamespace

    import langfuse_eval.cli as cli_module

    item = SimpleNamespace(experiment_item_id="item-1", trace_id="trace-1")
    old = SimpleNamespace(
        name="groundedness", value="false", updated_at=datetime(2026, 1, 1, tzinfo=UTC)
    )
    new = SimpleNamespace(
        name="groundedness", value="true", updated_at=datetime(2026, 1, 2, tzinfo=UTC)
    )
    code = SimpleNamespace(
        name="model_correct", value=1.0, updated_at=datetime(2026, 1, 2, tzinfo=UTC)
    )

    class FakeScoresApi:
        def __init__(self) -> None:
            self.calls = 0

        def get_many(self, *, trace_id, limit, cursor):
            self.calls += 1
            assert trace_id == "trace-1" and limit == 100 and cursor is None
            return SimpleNamespace(data=[old, new, code], meta=None)

    class FakeClient:
        api = SimpleNamespace(scores=FakeScoresApi())

    result = cli_module._scores_for_items(FakeClient(), [item])
    assert result == {"item-1": {"groundedness": "true", "model_correct": 1.0}}
