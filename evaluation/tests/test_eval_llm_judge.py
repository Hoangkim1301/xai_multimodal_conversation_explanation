"""Unit tests for evaluation/eval_llm_judge.py's pure logic (JSON parsing,
scoring helpers with a fake LLM). No real LLM calls or network access."""

from evaluation.eval_llm_judge import (
    JudgeScore,
    _parse_judge_json,
    score_contextualization,
    score_faithfulness,
)


def test_parse_judge_json_plain():
    result = _parse_judge_json('{"score": 85, "reasoning": "matches the tool output"}')
    assert result == {"score": 85, "reasoning": "matches the tool output"}


def test_parse_judge_json_markdown_fenced():
    raw = '```json\n{"score": 42, "reasoning": "partially faithful"}\n```'
    result = _parse_judge_json(raw)
    assert result["score"] == 42


def test_parse_judge_json_with_surrounding_prose():
    raw = 'Here is my judgment: {"score": 70, "reasoning": "ok"} Hope that helps!'
    result = _parse_judge_json(raw)
    assert result["score"] == 70


def test_parse_judge_json_clamps_out_of_range_score():
    result = _parse_judge_json('{"score": 150, "reasoning": "too high"}')
    assert result["score"] == 100

    result = _parse_judge_json('{"score": -20, "reasoning": "too low"}')
    assert result["score"] == 0


def test_parse_judge_json_invalid_json_returns_none_score():
    result = _parse_judge_json("I refuse to answer in JSON.")
    assert result["score"] is None
    assert "not valid JSON" in result["reasoning"]


def test_parse_judge_json_missing_score_field():
    result = _parse_judge_json('{"reasoning": "no score given"}')
    assert result["score"] is None


class _FakeLLMResponse:
    def __init__(self, content):
        self.content = content


class _FakeLLM:
    """Records the prompt it was called with and returns a fixed response."""

    def __init__(self, response_text: str):
        self.response_text = response_text
        self.last_prompt: str | None = None

    def invoke(self, prompt: str):
        self.last_prompt = prompt
        return _FakeLLMResponse(self.response_text)


def test_score_faithfulness_uses_injected_llm_and_parses_result():
    fake = _FakeLLM('{"score": 95, "reasoning": "accurately reflects the tool result"}')

    result = score_faithfulness(
        question="What does the model predict?",
        tool_result={"predicted_label": "spam", "confidence": 0.9},
        response="The model predicts spam with 90% confidence.",
        llm=fake,
    )

    assert isinstance(result, JudgeScore)
    assert result.score == 95
    assert "spam" in fake.last_prompt
    assert "predicted_label" in fake.last_prompt


def test_score_contextualization_uses_injected_llm_and_parses_result():
    fake = _FakeLLM('{"score": 80, "reasoning": "stays consistent with prior turn"}')

    result = score_contextualization(
        history=[
            {"role": "user", "content": "Predict for this instance."},
            {"role": "assistant", "content": "The model predicts spam."},
        ],
        latest_response="Because of feature X, it predicted spam.",
        llm=fake,
    )

    assert result.score == 80
    assert "Predict for this instance." in fake.last_prompt


def test_score_faithfulness_handles_list_content_response():
    """Some providers return content as a list of blocks rather than a plain
    string (matches backend/src/agent/message_utils.py's normalization need)."""

    class _ListContentLLM:
        def invoke(self, prompt):
            return _FakeLLMResponse([{"type": "text", "text": '{"score": 60, "reasoning": "ok"}'}])

    result = score_faithfulness(
        question="q",
        tool_result={"a": 1},
        response="r",
        llm=_ListContentLLM(),
    )
    assert result.score == 60
