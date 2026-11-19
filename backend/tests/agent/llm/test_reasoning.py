from src.agent.llm.reasoning import (
    REASONING_FIELDS,
    build_content,
    first_reasoning,
    text_block,
    thinking_block,
)


def test_reasoning_field_order_matches_the_live_endpoint_first():
    assert REASONING_FIELDS == ("reasoning", "reasoning_content", "reasoning_text")


def test_first_reasoning_reads_reasoning_field():
    assert first_reasoning({"reasoning": "step one"}) == "step one"


def test_first_reasoning_skips_empty_strings_and_keeps_whitespace_deltas():
    assert first_reasoning({"reasoning": "", "reasoning_content": "fallback"}) == "fallback"
    assert first_reasoning({"reasoning": " "}) == " "


def test_first_reasoning_uses_first_field_when_duplicates_present():
    assert first_reasoning({"reasoning": "same", "reasoning_content": "same"}) == "same"


def test_first_reasoning_returns_empty_when_no_reasoning_field():
    assert first_reasoning({"content": "answer"}) == ""
    assert first_reasoning({"reasoning": None}) == ""
    assert first_reasoning(None) == ""


def test_non_string_reasoning_is_logged_and_ignored(caplog):
    assert first_reasoning({"reasoning": 5}) == ""
    assert "non-string reasoning field" in caplog.text


def test_build_content_uses_indexed_blocks_for_thinking_and_text():
    assert build_content("think", "ans") == [thinking_block("think"), text_block("ans")]
    assert build_content("", "ans") == [text_block("ans")]
    assert build_content("think", None) == [thinking_block("think")]
    assert build_content("", "") == []
