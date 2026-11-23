"""Offline tests for the in-process judges (no network)."""

from __future__ import annotations

import json

import pytest

from langfuse_eval import judge_inprocess as jip


@pytest.mark.parametrize(
    ("reply", "verdict"),
    [
        ("true. Every claim is supported.", "true"),
        ("`false` The tool result contradicts it.", "false"),
        ("Unknown: the results are missing.", "unknown"),
        ("", "error"),
        ("maybe", "error"),
    ],
)
def test_parse_verdict_first_word_or_error(reply: str, verdict: str) -> None:
    assert jip.parse_verdict(reply)[0] == verdict


def test_extract_fields_maps_question_answer_and_tool_results() -> None:
    case_input = {"turns": [{"text": "Why high risk?"}, {"text": "And age?"}]}
    output = {
        "transcript": {
            "turns": [
                {
                    "answer": "Age drives it.",
                    "tool_calls": [
                        {"name": "get_local_explanation", "result": {"age": 0.42}},
                    ],
                },
                {"answer": "Age is 58.", "tool_calls": []},
            ]
        }
    }
    question, answer, context = jip.extract_fields(case_input, output)
    assert question == "Why high risk?\nAnd age?"
    assert answer == "Age drives it.\nAge is 58."
    assert context == 'get_local_explanation: {"age": 0.42}'


def test_extract_fields_shows_the_arguments_of_each_call() -> None:
    output = {
        "transcript": {
            "turns": [
                {
                    "answer": "a",
                    "tool_calls": [
                        {
                            "name": "get_prediction",
                            "args": {"instance": {"age": 58}},
                            "result": {"predicted_label": "high"},
                        },
                    ],
                }
            ]
        }
    }
    _, _, context = jip.extract_fields({"turns": []}, output)
    assert context == 'get_prediction({"instance": {"age": 58}}): {"predicted_label": "high"}'
    assert jip.called_tool_names(output) == ["get_prediction"]


def test_tool_descriptions_are_read_from_the_agent_tool_sources() -> None:
    descriptions = jip.load_tool_descriptions()
    assert "in-sample" in descriptions["get_model_performance"]
    rendered = jip.render_tool_descriptions(["get_model_performance", "nope"], descriptions)
    assert rendered.startswith("get_model_performance: Report model performance")
    message = jip.build_user_message("q", "a", "ctx", rendered)
    assert "<tool_descriptions>" in message
    assert "<tool_descriptions>" not in jip.build_user_message("q", "a", "ctx")
    assert "<question>\nq\n</question>" in message


def test_extract_fields_without_tool_results_says_so() -> None:
    _, _, context = jip.extract_fields({"turns": []}, {"transcript": {"turns": []}})
    assert context == "(no tool results)"


def test_extract_fields_keeps_failed_tool_call_with_its_error() -> None:
    output = {
        "transcript": {
            "turns": [
                {
                    "answer": "I don't see any image attached.",
                    "tool_calls": [
                        {
                            "name": "get_prediction",
                            "result": None,
                            "error": {"status": "not_executed", "reason": "Unknown model ID"},
                            "error_kind": "guard_refusal",
                        }
                    ],
                }
            ]
        }
    }
    _, _, context = jip.extract_fields({"turns": [{"text": "predict"}]}, output)
    assert context.startswith("get_prediction: FAILED (guard_refusal): ")
    assert "Unknown model ID" in context
    assert context != "(no tool results)"


def _write_prompts(directory, names):
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        (directory / name).write_text(f"# {name}", encoding="utf-8")


def test_five_judges_one_score_each_with_their_own_prompt(monkeypatch, tmp_path) -> None:
    _write_prompts(tmp_path, [spec.prompt_file for spec in jip.JUDGES])
    monkeypatch.setenv("LLM_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.delenv("JUDGE_INPROC_MODEL", raising=False)
    calls: list[tuple[str, str]] = []

    def fake_call(system, user, *, model, base_url, api_key):
        calls.append((system, model))
        return "true. ok"

    monkeypatch.setattr(jip, "call_judge", fake_call)
    evaluate = jip.make_judge_item_evaluator(judges_dir=tmp_path)
    scores = evaluate(
        input={"turns": [{"text": "q"}]},
        output={"transcript": {"turns": [{"answer": "a", "tool_calls": []}]}},
        expected_output={},
        metadata={},
    )
    assert [s["name"] for s in scores] == [spec.score_name for spec in jip.JUDGES]
    assert all(s["value"] == "true" for s in scores)
    assert [system for system, _ in calls] == [
        jip.JUDGE_PREAMBLE + f"# {spec.prompt_file}" for spec in jip.JUDGES
    ]
    assert {model for _, model in calls} == {jip.DEFAULT_MODEL}


def test_judge_failure_becomes_error_and_other_judges_still_run(monkeypatch, tmp_path) -> None:
    _write_prompts(tmp_path, [spec.prompt_file for spec in jip.JUDGES])
    monkeypatch.setenv("LLM_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    replies = iter(
        ["false. x", RuntimeError("judge HTTP 409"), "true. y", "true. z", "true. w", "true. v"]
    )

    def scripted(*args, **kwargs):
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(jip, "call_judge", scripted)
    evaluate = jip.make_judge_item_evaluator(judges_dir=tmp_path)
    scores = evaluate(input={}, output={}, expected_output={}, metadata={})
    assert [s["value"] for s in scores] == ["false", "error", "true", "true", "true", "true"]
    assert "judge HTTP 409" in scores[1]["comment"]


def test_reasons_are_appended_per_judge(monkeypatch, tmp_path) -> None:
    _write_prompts(tmp_path, [spec.prompt_file for spec in jip.JUDGES])
    monkeypatch.setenv("LLM_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setattr(jip, "call_judge", lambda *a, **k: "true. supported by the results")
    reasons = tmp_path / "reasons" / "run.jsonl"
    evaluate = jip.make_judge_item_evaluator(judges_dir=tmp_path, reasons_path=reasons)
    evaluate(input={"turns": [{"text": "q"}]}, output={}, expected_output={}, metadata={})
    records = [json.loads(line) for line in reasons.read_text(encoding="utf-8").splitlines()]
    assert [r["judge"] for r in records] == [spec.score_name for spec in jip.JUDGES]
    assert records[0]["reason"] == "supported by the results"
    assert len({r["input_fingerprint"] for r in records}) == 1


def test_evaluator_refuses_to_build_without_gateway_env(monkeypatch) -> None:
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="LLM_BASE_URL and LLM_API_KEY"):
        jip.make_judge_item_evaluator()


class _Reply:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None

    def read(self) -> bytes:
        return self._payload


def _http_error(code: int):
    import io
    import urllib.error

    return urllib.error.HTTPError("u", code, "x", {}, io.BytesIO(b"overloaded"))


def test_call_judge_retries_transient_gateway_errors(monkeypatch) -> None:
    import urllib.request

    outcomes = [
        _http_error(529),
        _http_error(529),
        _Reply(b'{"choices": [{"message": {"content": "true. ok"}}]}'),
    ]

    def fake_urlopen(request, timeout):
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    sleeps: list[float] = []
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(jip.time, "sleep", sleeps.append)
    reply = jip.call_judge("s", "u", model="m", base_url="https://x/v1", api_key="k")
    assert reply == "true. ok"
    assert sleeps == [5.0, 10.0]


def test_call_judge_does_not_retry_client_errors(monkeypatch) -> None:
    import urllib.request

    calls: list[int] = []

    def fake_urlopen(request, timeout):
        calls.append(1)
        raise _http_error(422)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(jip.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="judge HTTP 422"):
        jip.call_judge("s", "u", model="m", base_url="https://x/v1", api_key="k")
    assert len(calls) == 1


def test_model_catalog_shown_for_the_models_the_agent_used() -> None:
    output = {
        "transcript": {
            "turns": [
                {"tool_calls": [{"name": "get_prediction", "args": {"model_id": "m1"}}]},
                {"tool_calls": [{"name": "get_prediction", "args": {"model_id": "m1"}}]},
            ]
        }
    }
    catalog = {
        "m1": {"model_id": "m1", "name": "heart-risk", "feature_names": ["age"]},
        "m2": {"model_id": "m2", "name": "other"},
    }
    assert jip.called_model_ids(output) == ["m1"]
    rendered = jip.render_model_catalog(["m1", "zz"], catalog)
    assert rendered.splitlines()[0].count("heart-risk") == 1
    assert "other" in rendered  # unused models are listed after the used ones
    message = jip.build_user_message("q", "a", "ctx", "", rendered)
    assert "<model_catalog>" in message and '"feature_names": ["age"]' in message
    assert "<model_catalog>" not in jip.build_user_message("q", "a", "ctx")


def test_unreachable_model_catalog_is_empty() -> None:
    assert jip.load_model_catalog("http://127.0.0.1:1") == {}
    assert jip.load_model_catalog("ftp://x") == {}
