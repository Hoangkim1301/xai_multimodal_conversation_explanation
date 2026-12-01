import asyncio
import base64
import json

import pytest

from slack_gateway.config import ConfigError, load_settings, parse_channels
from slack_gateway.formatting import (
    final_reply,
    new_messages,
    split_text,
    strip_mention,
    to_slack_mrkdwn,
    tool_images,
)
from slack_gateway.sessions import SessionLocks, session_thread_id

PNG_A = b"\x89PNG-a"
PNG_B = b"\x89PNG-b"


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def test_thread_id_is_deterministic_and_distinct_per_slack_thread():
    one = session_thread_id("T1", "C1", "1.1")
    assert one == session_thread_id("T1", "C1", "1.1")
    assert one != session_thread_id("T1", "C1", "1.2")
    assert one != session_thread_id("T1", "C2", "1.1")


def test_new_messages_and_final_reply_ignore_earlier_turns():
    messages = [
        {"type": "human", "content": "old"},
        {"type": "ai", "content": "old answer"},
        {"type": "human", "content": "new"},
        {"type": "ai", "content": [{"type": "text", "text": "calling"}], "tool_calls": [{}]},
        {"type": "tool", "content": "{}"},
        {"type": "ai", "content": "final answer"},
    ]
    produced = new_messages(messages)
    assert [m["type"] for m in produced] == ["ai", "tool", "ai"]
    assert final_reply(produced) == "final answer"


def test_tool_images_prefers_original_overlay_and_gives_one_per_tool_message():
    both = {"overlay_b64": _b64(PNG_A), "original_overlay_b64": _b64(PNG_B)}
    nested = {"result": {"heatmap_b64": _b64(PNG_A)}}
    messages = [
        {"type": "tool", "name": "get_local_explanation", "content": json.dumps(both)},
        {"type": "tool", "name": "explain_why_not", "content": json.dumps(nested)},
        {"type": "tool", "name": "get_prediction", "content": json.dumps({"label": "x"})},
        {"type": "tool", "name": "broken", "content": "not json"},
    ]
    assert tool_images(messages) == [
        ("get_local_explanation", PNG_B),
        ("explain_why_not", PNG_A),
    ]


def test_tool_images_skips_invalid_base64():
    content = json.dumps({"overlay_b64": "***not base64***"})
    assert tool_images([{"type": "tool", "content": content}]) == []


def test_slack_text_helpers():
    converted = to_slack_mrkdwn("## Title\n**bold** [x](https://a.b)")
    assert converted == "*Title*\n*bold* <https://a.b|x>"
    assert strip_mention("<@U1> hello <@U1>", "U1") == "hello"
    chunks = split_text("a" * 10 + "\n" + "b" * 10, limit=12)
    assert chunks == ["a" * 10 + "\n", "b" * 10]
    assert all(len(c) <= 12 for c in split_text("x" * 30, limit=12))


def test_parse_channels_accepts_commas_and_spaces():
    assert parse_channels("C1, C2 C3") == frozenset({"C1", "C2", "C3"})


def test_settings_refuse_empty_allowlist(monkeypatch):
    monkeypatch.setattr("slack_gateway.config.load_dotenv", lambda _path: None)
    monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-1")
    monkeypatch.setenv("SLACK_APP_TOKEN", "xapp-1")
    monkeypatch.setenv("SLACK_ALLOWED_CHANNELS", "")
    with pytest.raises(ConfigError, match="SLACK_ALLOWED_CHANNELS"):
        load_settings()


def test_session_locks_run_one_turn_at_a_time_in_arrival_order():
    async def scenario() -> list[str]:
        locks = SessionLocks()
        order: list[str] = []

        async def turn(name: str) -> None:
            async with locks.get("t"):
                order.append(f"start {name}")
                await asyncio.sleep(0.01)
                order.append(f"end {name}")

        await asyncio.gather(turn("a"), turn("b"), turn("c"))
        return order

    assert asyncio.run(scenario()) == [
        "start a", "end a", "start b", "end b", "start c", "end c",
    ]
