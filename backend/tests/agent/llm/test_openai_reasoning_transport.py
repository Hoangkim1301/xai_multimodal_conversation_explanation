"""Regression test for ReasoningChatOpenAI through the public invoke/stream paths.

Only the HTTP transport is mocked, so the OpenAI client, LangChain's chunk
conversion and the subclass overrides all run for real.
"""

import json

import httpx
import pytest

from src.agent import llm_factory
from src.agent.llm.openai_chat import ReasoningChatOpenAI
from src.agent.llm.reasoning import text_block, thinking_block
from src.config.runtime_config import LLMConfig


def _sse(deltas: list[dict]) -> bytes:
    events = []
    for index, delta in enumerate(deltas):
        finish = "stop" if index == len(deltas) - 1 else None
        chunk = {
            "id": "c1",
            "object": "chat.completion.chunk",
            "model": "m",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        events.append(f"data: {json.dumps(chunk)}\n\n")
    events.append("data: [DONE]\n\n")
    return "".join(events).encode()


def _make_llm(field: str) -> ReasoningChatOpenAI:
    deltas = [
        {"role": "assistant", field: "Let me "},
        {field: "think."},
        {"content": "Hel"},
        {"content": "lo"},
        {},
    ]
    full = {
        "id": "c1",
        "object": "chat.completion",
        "model": "m",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "Hello", field: "Let me think."},
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if json.loads(request.content).get("stream"):
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=_sse(deltas)
            )
        return httpx.Response(200, json=full)

    return ReasoningChatOpenAI(
        model="m",
        base_url="http://gpu-host:8000/v1",
        api_key="test",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


@pytest.mark.parametrize("field", ["reasoning", "reasoning_content"])
def test_invoke_returns_thinking_block_then_text_block(field):
    result = _make_llm(field).invoke("hi")

    assert result.content == [thinking_block("Let me think."), text_block("Hello")]


@pytest.mark.parametrize("field", ["reasoning", "reasoning_content"])
def test_stream_merges_to_thinking_block_at_0_and_text_block_at_1(field):
    chunks = list(_make_llm(field).stream("hi"))

    for chunk in chunks:
        assert isinstance(chunk.content, list), chunk.content  # never a plain string
    merged = chunks[0]
    for chunk in chunks[1:]:
        merged = merged + chunk
    assert merged.content == [thinking_block("Let me think."), text_block("Hello")]
    assert merged.content[0]["index"] == 0
    assert merged.content[1]["index"] == 1


def test_create_llm_openai_compatible_builds_reasoning_chat_openai(monkeypatch):
    monkeypatch.setattr(
        llm_factory,
        "llm_config",
        lambda: LLMConfig("openai-compatible", "http://gpu-host:8000/v1", None, "m"),
    )

    assert type(llm_factory.create_llm()) is ReasoningChatOpenAI
