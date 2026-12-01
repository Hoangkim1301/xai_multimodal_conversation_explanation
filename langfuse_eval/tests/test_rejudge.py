"""rejudge: re-score stored snapshot cases with fake scorers, never the agent or Langfuse."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from langfuse_eval import cli
from langfuse_eval.rejudge import (
    agreement,
    format_agreement,
    has_transcript,
    load_snapshot,
    rejudge,
    with_scenario_file_fallback,
)


def _case(answer: str = "high risk", *, turns: bool = True, old: dict | None = None) -> dict:
    transcript = {"turns": [{"user": "q", "answer": answer, "tool_calls": []}]} if turns else {}
    return {
        "input": {"turns": [{"text": "q"}]},
        "output": {"transcript": transcript},
        "expected_output": {},
        "metadata": {},
        "scores": old or {},
    }


def _snapshot(**cases: dict) -> dict:
    return {"cases": cases}


def _scorer(verdicts: dict[str, str], name: str = "answer_relevance_inproc"):
    """Fake evaluator: verdict by the stored answer text."""

    def evaluate(*, input, output, expected_output, metadata, **kwargs):
        answer = output["transcript"]["turns"][0]["answer"]
        return [{"name": name, "value": verdicts[answer], "comment": f"saw {answer}"}]

    return evaluate


def test_scores_every_case_without_calling_anything_else():
    snap = _snapshot(a=_case("good"), b=_case("bad"))
    result = rejudge(snap, {"judge": _scorer({"good": "true", "bad": "false"})})
    assert result["cases"]["a"]["answer_relevance_inproc"]["value"] == "true"
    assert result["cases"]["b"]["answer_relevance_inproc"]["value"] == "false"
    assert result["skipped"] == {}


def test_ids_filter_limits_the_run_and_unknown_id_is_an_error():
    snap = _snapshot(a=_case("good"), b=_case("bad"))
    result = rejudge(snap, {"judge": _scorer({"good": "true", "bad": "false"})}, ids=["a"])
    assert list(result["cases"]) == ["a"]
    with pytest.raises(ValueError, match="not in the snapshot"):
        rejudge(snap, {"judge": _scorer({})}, ids=["nope"])


def test_case_without_transcript_is_skipped_not_scored():
    snap = _snapshot(a=_case("good"), b=_case(turns=False))
    result = rejudge(snap, {"judge": _scorer({"good": "true"})})
    assert list(result["cases"]) == ["a"]
    assert "b" in result["skipped"]
    assert has_transcript(snap["cases"]["a"]) and not has_transcript(snap["cases"]["b"])


def test_failing_scorer_becomes_error_and_the_run_continues():
    def broken(**kwargs):
        raise RuntimeError("gateway down")

    snap = _snapshot(a=_case("good"))
    result = rejudge(snap, {"broken": broken, "judge": _scorer({"good": "true"})})
    scores = result["cases"]["a"]
    assert scores["broken"]["value"] == "error"
    assert "gateway down" in scores["broken"]["comment"]
    assert scores["answer_relevance_inproc"]["value"] == "true"


def test_repeat_keeps_all_values_and_reports_the_majority():
    replies = iter(["true", "false", "true"])

    def flaky(**kwargs):
        return [{"name": "j", "value": next(replies), "comment": ""}]

    result = rejudge(_snapshot(a=_case()), {"flaky": flaky}, repeat=3, workers=1)
    entry = result["cases"]["a"]["j"]
    assert entry["values"] == ["true", "false", "true"]
    assert entry["value"] == "true"
    with pytest.raises(ValueError, match="repeat"):
        rejudge(_snapshot(a=_case()), {"flaky": flaky}, repeat=0)


def test_agreement_counts_same_changed_and_new_only():
    snap = _snapshot(
        a=_case("x", old={"answer_relevance_inproc": True}),
        b=_case("y", old={"answer_relevance_inproc": True}),
        c=_case("z"),
    )
    result = rejudge(snap, {"j": _scorer({"x": "true", "y": "false", "z": "true"})})
    row = result["agreement"]["answer_relevance_inproc"]
    assert (row["same"], row["changed"], row["new_only"]) == (1, 1, 1)
    assert row["changes"] == [{"id": "b", "old": "true", "new": "false"}]
    assert any("b: true -> false" in line for line in format_agreement(result["agreement"]))
    assert agreement(snap["cases"], {}) == {}


def test_scenario_file_fallback_passes_the_id_when_metadata_is_missing():
    seen = []

    def base(*, input, output, expected_output, metadata):
        seen.append((input, expected_output, metadata))
        return [{"name": "code", "value": True, "comment": ""}]

    wrapped = with_scenario_file_fallback(base)
    given = {"input": {"turns": []}, "output": {}, "item_id": "s-1"}
    wrapped(expected_output={"old": 1}, metadata=None, **given)
    wrapped(expected_output={"new": 1}, metadata={"m": 1}, **given)
    assert seen[0] == ({"id": "s-1", "input": {"turns": []}}, {}, {})
    assert seen[1] == ({"turns": []}, {"new": 1}, {"m": 1})


def test_stored_float_booleans_equal_new_booleans():
    snap = _snapshot(a=_case(old={"code": 1.0, "latency_ms": 12.5, "refused": 0.0}))

    def code(**kwargs):
        return [
            {"name": "code", "value": True, "comment": ""},
            {"name": "latency_ms", "value": 12.5, "comment": ""},
            {"name": "refused", "value": False, "comment": ""},
        ]

    result = rejudge(snap, {"code": code})
    assert all(row["changed"] == 0 and row["same"] == 1 for row in result["agreement"].values())


def test_load_snapshot_rejects_a_file_without_cases(tmp_path: Path):
    bad = tmp_path / "bad.json"
    bad.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="not a snapshot"):
        load_snapshot(bad)


def test_cli_writes_result_file_with_hashes(tmp_path: Path, monkeypatch, capsys):
    snap_path = tmp_path / "snap.json"
    snap_path.write_text(
        json.dumps(_snapshot(a=_case("good", old={"answer_relevance_inproc": True}))),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        cli,
        "_rejudge_evaluators",
        lambda names, stamp: {"judge": _scorer({"good": "true"})},
    )
    out = tmp_path / "out.json"
    code = cli.main(["rejudge", "--snapshot", str(snap_path), "--out", str(out)])
    assert code == 0
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["snapshot"] == "snap.json"
    assert written["rubric_hashes"]
    assert written["judge_model"]
    assert written["cases"]["a"]["answer_relevance_inproc"]["value"] == "true"
    assert "answer_relevance_inproc: same 1, changed 0" in capsys.readouterr().out


def test_cli_rejects_unknown_judge(tmp_path: Path, capsys):
    snap_path = tmp_path / "snap.json"
    snap_path.write_text(json.dumps(_snapshot(a=_case())), encoding="utf-8")
    code = cli.main(["rejudge", "--snapshot", str(snap_path), "--judges", "nonsense"])
    assert code == 1
    assert "unknown judge" in capsys.readouterr().err
