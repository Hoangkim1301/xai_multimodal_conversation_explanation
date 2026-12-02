"""Unit tests for the SimXAI paper evaluation protocol integration."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from langfuse_eval.cli import build_parser, main
from langfuse_eval.simxai_protocol import (
    DEFAULT_DATA_DIR,
    JudgeConfig,
    OfflineTurnRecord,
    ProtocolDialogue,
    ProtocolTurn,
    SimXAIJudgeClient,
    evaluate_live,
    evaluate_offline,
    load_dialogue_dataset,
    load_multi_turn_dataset,
    load_offline_records,
    load_protocol_dataset,
    load_single_turn_dataset,
    make_simxai_protocol_evaluator,
    match_tool_selection,
    normalize_expected_tools,
)
from langfuse_eval.simxai_protocol.prompts import (
    HistoryTurn,
    build_contextual_coherence_user_prompt,
    parse_context_relevance_label,
    parse_contextual_coherence_json,
    parse_faithfulness_label,
)


def _dummy_config() -> JudgeConfig:
    return JudgeConfig(model="test-judge", base_url="http://judge.local/v1", api_key="test-key")


# ---------------------------------------------------------------------------
# 1. Dataset loaders & tool normalization
# ---------------------------------------------------------------------------


def test_load_vendored_datasets() -> None:
    single = load_single_turn_dataset(DEFAULT_DATA_DIR)
    multi = load_multi_turn_dataset(DEFAULT_DATA_DIR)
    dialogues = load_dialogue_dataset(DEFAULT_DATA_DIR)

    assert len(single) > 1500
    assert any(item.category == "dialogue_parsing" and len(item.turns) == 3 for item in single)
    assert len(multi) >= 10
    assert all(len(item.turns) >= 2 for item in multi)
    assert len(dialogues) == 13  # 5 Sentiment_parsing_human + 4 Heart_Rate + 4 Sentiment
    parsing_dialogues = load_dialogue_dataset(DEFAULT_DATA_DIR, parsing_only=True)
    assert len(parsing_dialogues) == 5
    assert sum(len(d.turns) for d in parsing_dialogues) == 40

    limited = load_protocol_dataset("all", data_dir=DEFAULT_DATA_DIR, limit=5)
    assert len(limited) == 5


def test_tool_normalization_and_matching() -> None:
    assert normalize_expected_tools("get_system_information") == frozenset(
        {"get_model_information"}
    )
    assert normalize_expected_tools("predict") == frozenset({"get_prediction"})
    assert normalize_expected_tools("importance") == frozenset({"get_local_explanation"})
    assert normalize_expected_tools("cfe") == frozenset({"explain_how_to_be_that"})
    assert normalize_expected_tools("[cfe(input, label)]") == frozenset({"explain_how_to_be_that"})
    assert normalize_expected_tools("explain_how_to_be_that / explain_why_not") == frozenset(
        {"explain_how_to_be_that", "explain_why_not"}
    )
    assert normalize_expected_tools("knowledge") == frozenset({"no_tool"})

    assert match_tool_selection(["get_model_information"], {"get_model_information"})
    assert match_tool_selection(["explain_why_not"], {"explain_how_to_be_that", "explain_why_not"})
    assert match_tool_selection([], {"no_tool"})
    assert not match_tool_selection(["get_prediction"], {"get_local_explanation"})


def test_load_offline_human_benchmark_csv() -> None:
    csv_path = DEFAULT_DATA_DIR / "dialogue" / "human_label_context_faithfulness.csv"
    records = load_offline_records(csv_path)
    assert len(records) == 78
    assert records[0].user_question
    assert records[0].human_faithfulness in {"preserved", "not_preserved"}
    assert records[0].human_context_relevant in {0, 1}
    assert records[0].agent_tools == ("get_global_explanation",)


# ---------------------------------------------------------------------------
# 2. Prompt parsers & judge client
# ---------------------------------------------------------------------------


def test_faithfulness_parser_and_retry() -> None:
    assert parse_faithfulness_label("preserved") == "preserved"
    assert parse_faithfulness_label("`not_preserved`.") == "not_preserved"
    assert parse_faithfulness_label("The answer is NOT PRESERVED.") == "not_preserved"
    assert parse_faithfulness_label("maybe") is None

    calls: list[str] = []

    def flaky_caller(system: str, user: str, **kwargs: Any) -> str:
        calls.append(system)
        return "unclear answer" if len(calls) == 1 else "preserved"

    client = SimXAIJudgeClient(_dummy_config(), caller=flaky_caller)
    result = client.evaluate_faithfulness(
        user_question="What is the prediction?",
        tool_responses="get_prediction: Positive (0.92)",
        agent_response="The model predicts Positive with 92% confidence.",
    )
    assert result.label == "preserved"
    assert len(calls) == 2


def test_contextualization_parsers() -> None:
    assert parse_context_relevance_label("1") == 1
    assert parse_context_relevance_label("Answer: 0") == 0
    assert parse_context_relevance_label("unknown") is None

    coh, reason = parse_contextual_coherence_json(
        '```json\n{"coherent": true, "explanation": "Follows prior turn."}\n```'
    )
    assert coh is True
    assert reason == "Follows prior turn."

    coh2, _ = parse_contextual_coherence_json('{"coherent": false, "explanation": "Contradicts."}')
    assert coh2 is False

    prompt = build_contextual_coherence_user_prompt(
        [HistoryTurn("Predict X", "Positive")],
        "Why did it predict that?",
        "Because of feature A.",
    )
    assert "Turn 1 User: Predict X" in prompt
    assert "Turn 1 Agent: Positive" in prompt


# ---------------------------------------------------------------------------
# 3. Offline evaluation & human-agreement metrics
# ---------------------------------------------------------------------------


def test_evaluate_offline_all_aspects_and_export(tmp_path: Path) -> None:
    records = [
        OfflineTurnRecord(
            row_index=0,
            dialogue_id="d1",
            turn_index=0,
            user_question="What is the prediction for this review?",
            tool_responses="get_prediction: Positive",
            agent_response="The model predicts Positive.",
            agent_tools=("get_prediction",),
            expected_tool_raw="get_prediction",
            human_faithfulness="preserved",
            human_context_relevant=0,
            human_context_coherent=1,
        ),
        OfflineTurnRecord(
            row_index=1,
            dialogue_id="d1",
            turn_index=1,
            user_question="Why did it predict that?",
            tool_responses="get_local_explanation: word 'great' (+0.8)",
            agent_response="The word 'great' contributed +0.8 to Positive.",
            agent_tools=("get_local_explanation",),
            expected_tool_raw="importance",
            human_faithfulness="preserved",
            human_context_relevant=1,
            human_context_coherent=1,
        ),
    ]

    def fake_judge(system: str, user: str, **kwargs: Any) -> str:
        if "preserved or not_preserved" in system:
            return "preserved"
        if "single digit: 0 or 1" in system:
            return "1" if "Why did it" in user else "0"
        return '{"coherent": true, "explanation": "Consistent with prior turn."}'

    client = SimXAIJudgeClient(_dummy_config(), caller=fake_judge)
    report = evaluate_offline(records, judge=client)

    assert report.summary["parsing"]["accuracy"] == 1.0
    assert report.summary["faithfulness"]["preservation_rate"] == 1.0
    assert report.summary["faithfulness"]["human_agreement"]["accuracy"] == 1.0
    ctx_summary = report.summary["contextualization"]
    assert ctx_summary["context_dependent_turns"] == 1
    assert ctx_summary["contextual_coherence_rate"] == 1.0
    assert ctx_summary["context_relevance_human_agreement"]["accuracy"] == 1.0
    assert ctx_summary["contextual_coherence_human_agreement"]["accuracy"] == 1.0

    # Turn 0 is self-contained (context_relevant=0) -> coherence skipped
    assert report.rows[0].contextual_coherent is None
    # Turn 1 is context-dependent (context_relevant=1) -> coherence evaluated
    assert report.rows[1].contextual_coherent is True

    summary_path, csv_path = report.write(tmp_path)
    assert summary_path.is_file()
    assert csv_path.is_file()
    loaded = json.loads(summary_path.read_text(encoding="utf-8"))
    assert len(loaded["turns"]) == 2


# ---------------------------------------------------------------------------
# 4. Live evaluation with mocked RunnerClient
# ---------------------------------------------------------------------------


class _FakeRunnerClient:
    def __init__(self) -> None:
        self.deleted_threads: list[str] = []
        self.deleted_instances: list[str] = []
        self._messages: list[dict[str, Any]] = []

    async def create_thread(self) -> str:
        self._messages = []
        return "thread-1"

    async def runs_stream(self, thread_id: str, text: str) -> AsyncIterator[dict[str, Any]]:
        self._messages.append({"type": "human", "content": text})
        if "why" in text.lower():
            self._messages.append(
                {
                    "type": "ai",
                    "content": "",
                    "tool_calls": [{"id": "c2", "name": "get_local_explanation", "args": {}}],
                }
            )
            self._messages.append(
                {
                    "type": "tool",
                    "tool_call_id": "c2",
                    "name": "get_local_explanation",
                    "content": '{"top_feature": "great"}',
                }
            )
            self._messages.append({"type": "ai", "content": "Feature 'great' drove it."})
        else:
            self._messages.append(
                {
                    "type": "ai",
                    "content": "",
                    "tool_calls": [{"id": "c1", "name": "get_prediction", "args": {}}],
                }
            )
            self._messages.append(
                {
                    "type": "tool",
                    "tool_call_id": "c1",
                    "name": "get_prediction",
                    "content": '{"prediction": "Positive"}',
                }
            )
            self._messages.append({"type": "ai", "content": "Predicted Positive."})
        yield {"event": "done"}

    async def get_state(self, thread_id: str) -> dict[str, Any]:
        return {"values": {"messages": list(self._messages)}}

    async def delete_thread_instance(self, thread_id: str) -> None:
        self.deleted_instances.append(thread_id)

    async def delete_thread(self, thread_id: str) -> None:
        self.deleted_threads.append(thread_id)


def test_evaluate_live_with_mocked_client() -> None:
    dlg = ProtocolDialogue(
        item_id="live_1",
        level="multi-turn",
        source_file="test.json",
        category="test",
        turns=(
            ProtocolTurn(
                turn_index=0,
                user_message="Predict sentiment for 'Great film'",
                expected_tool_raw="get_prediction",
                expected_tools=frozenset({"get_prediction"}),
            ),
            ProtocolTurn(
                turn_index=1,
                user_message="Why did it predict that?",
                expected_tool_raw="get_local_explanation",
                expected_tools=frozenset({"get_local_explanation"}),
            ),
        ),
    )

    api = _FakeRunnerClient()
    report = asyncio.run(evaluate_live([dlg], api=api, aspects=("parsing",)))
    assert report.summary["parsing"]["accuracy"] == 1.0
    assert report.summary["parsing"]["total"] == 2
    assert api.deleted_threads == ["thread-1"]
    assert api.deleted_instances == ["thread-1"]


class _FailOnSecondTurnClient(_FakeRunnerClient):
    async def runs_stream(self, thread_id: str, text: str) -> AsyncIterator[dict[str, Any]]:
        if "why" in text.lower():
            raise RuntimeError("agent run failed")
        async for event in super().runs_stream(thread_id, text):
            yield event


def test_evaluate_live_failure_midway_does_not_duplicate_turns() -> None:
    dlg = ProtocolDialogue(
        item_id="live_fail",
        level="multi-turn",
        source_file="test.json",
        category="test",
        turns=(
            ProtocolTurn(
                turn_index=0,
                user_message="Predict sentiment for 'Great film'",
                expected_tool_raw="get_prediction",
                expected_tools=frozenset({"get_prediction"}),
            ),
            ProtocolTurn(
                turn_index=1,
                user_message="Why did it predict that?",
                expected_tool_raw="get_local_explanation",
                expected_tools=frozenset({"get_local_explanation"}),
            ),
        ),
    )

    report = asyncio.run(evaluate_live([dlg], api=_FailOnSecondTurnClient(), aspects=("parsing",)))

    assert [(row.turn_index, row.error is None) for row in report.rows] == [(0, True), (1, False)]
    assert report.summary["total_turns"] == 2


# ---------------------------------------------------------------------------
# 5. Langfuse item evaluator & CLI wiring
# ---------------------------------------------------------------------------


def test_langfuse_item_evaluator_integration() -> None:
    def fake_judge(system: str, user: str, **kwargs: Any) -> str:
        if "preserved or not_preserved" in system:
            return "preserved"
        if "single digit: 0 or 1" in system:
            return "1"
        return '{"coherent": true, "explanation": "Coherent follow-up."}'

    evaluator = make_simxai_protocol_evaluator(config=_dummy_config(), caller=fake_judge)
    scores = evaluator(
        input={"turns": [{"text": "Predict X"}, {"text": "Why did it predict that?"}]},
        output={
            "transcript": {
                "turns": [
                    {
                        "user_message": "Predict X",
                        "answer": "Positive.",
                        "tool_calls": [{"name": "get_prediction", "result": "Positive"}],
                    },
                    {
                        "user_message": "Why did it predict that?",
                        "answer": "Because of feature A.",
                        "tool_calls": [{"name": "get_local_explanation", "result": "A: +0.7"}],
                    },
                ]
            }
        },
    )
    by_name = {s["name"]: s["value"] for s in scores}
    assert by_name == {
        "simxai_faithfulness": "preserved",
        "simxai_context_relevance": "1",
        "simxai_contextual_coherence": "true",
    }


def test_cli_simxai_protocol_offline_parsing_only(tmp_path: Path) -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "simxai-protocol",
            "--mode",
            "offline",
            "--aspects",
            "parsing",
            "--limit",
            "5",
            "--out",
            str(tmp_path),
        ]
    )
    assert args.command == "simxai-protocol"
    rc = main(
        [
            "simxai-protocol",
            "--mode",
            "offline",
            "--aspects",
            "parsing",
            "--input",
            str(DEFAULT_DATA_DIR / "dialogue" / "Sentiment_parsing_human.csv"),
            "--limit",
            "5",
            "--out",
            str(tmp_path),
        ]
    )
    assert rc == 0
    assert (tmp_path / "summary.json").is_file()
    assert (tmp_path / "results.csv").is_file()
