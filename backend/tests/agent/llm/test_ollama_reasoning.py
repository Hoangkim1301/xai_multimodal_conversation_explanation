"""Regression tests for ChatOllama(output_version="v1") as built by create_llm().

Only the Ollama client is mocked; every test goes through the public invoke/stream
paths of the model returned by the factory.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

from src.agent import llm_factory
from src.agent.message_utils import message_content_to_text, normalize_ai_message_content
from src.agent.middleware import TurnContext
from src.config.runtime_config import LLMConfig


def _part(content="", thinking=None, tool_calls=None):
    message = {"role": "assistant", "content": content}
    if thinking is not None:
        message["thinking"] = thinking
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {"model": "m", "message": message, "done": False}


DONE = {
    "model": "m",
    "message": {"role": "assistant", "content": ""},
    "done": True,
    "done_reason": "stop",
}
TEXT_STREAM = [_part(thinking="Let me "), _part(thinking="think."), _part("Hel"), _part("lo"), DONE]
TOOL_STREAM = [
    _part(thinking="need tool"),
    _part(tool_calls=[{"function": {"name": "get_prediction", "arguments": {"x": 1}}}]),
    DONE,
]
FINAL_STREAM = [_part("The answer is 42"), DONE]


@tool
def get_prediction(x: int) -> str:
    """Predict."""
    return "42"


@pytest.fixture
def make_llm(monkeypatch):
    """Build the model through create_llm() with a scripted Ollama client."""
    monkeypatch.setattr(
        llm_factory,
        "llm_config",
        lambda: LLMConfig("ollama", "http://localhost:11434", None, "m"),
    )

    def build(*streams):
        llm = llm_factory.create_llm()
        sent = []

        def chat(**params):
            sent.append(params)
            return iter(streams[min(len(sent), len(streams)) - 1])

        async def achat(**params):
            sent.append(params)
            for part in streams[min(len(sent), len(streams)) - 1]:
                yield part

        llm._client = MagicMock(chat=MagicMock(side_effect=chat))
        llm._async_client = MagicMock(chat=AsyncMock(side_effect=lambda **p: achat(**p)))
        return llm

    return build


def test_invoke_returns_reasoning_block_and_text_block(make_llm):
    result = make_llm(TEXT_STREAM).invoke("hi")

    assert result.content == [
        {"type": "reasoning", "reasoning": "Let me think."},
        {"type": "text", "text": "Hello"},
    ]
    assert result.response_metadata["output_version"] == "v1"


def test_stream_chunks_merge_to_one_reasoning_and_one_text_block(make_llm):
    chunks = list(make_llm(TEXT_STREAM).stream("hi"))

    for chunk in chunks:
        assert isinstance(chunk.content, list), chunk.content  # never a plain string
    merged = chunks[0]
    for chunk in chunks[1:]:
        merged = merged + chunk
    assert merged.content == [
        {"type": "reasoning", "reasoning": "Let me think.", "index": 0},
        {"type": "text", "text": "Hello", "index": 1},
    ]


async def test_astream_chunks_merge_to_one_reasoning_and_one_text_block(make_llm):
    chunks = [chunk async for chunk in make_llm(TEXT_STREAM).astream("hi")]

    assert all(isinstance(chunk.content, list) for chunk in chunks)
    merged = chunks[0]
    for chunk in chunks[1:]:
        merged = merged + chunk
    assert merged.content == [
        {"type": "reasoning", "reasoning": "Let me think.", "index": 0},
        {"type": "text", "text": "Hello", "index": 1},
    ]


def test_text_helper_ignores_reasoning_block(make_llm):
    result = make_llm(TEXT_STREAM).invoke("hi")

    assert message_content_to_text(result.content) == "Hello"


def _replay_history(ai: AIMessage):
    call_id = ai.tool_calls[0]["id"]
    return [HumanMessage("q"), ai, ToolMessage(content="42", tool_call_id=call_id)]


def _assistant_request(llm):
    """The assistant message of the last request sent to the (mocked) Ollama client."""
    messages = llm._client.chat.call_args_list[-1].kwargs["messages"]
    return next(m for m in messages if m["role"] == "assistant")


def test_reasoning_and_tool_call_turn_can_be_replayed(make_llm):  # ValueError regression
    base = make_llm(TOOL_STREAM, FINAL_STREAM)
    llm = base.bind_tools([get_prediction])
    ai = llm.invoke([HumanMessage("q")])
    assert ai.tool_calls and ai.content[0]["type"] == "reasoning"

    reply = llm.invoke(_replay_history(ai))

    assert message_content_to_text(reply.content) == "The answer is 42"
    sent = _assistant_request(base)
    assert sent["thinking"] == "need tool"
    assert sent["tool_calls"][0]["function"]["name"] == "get_prediction"


def test_streamed_reasoning_and_tool_call_turn_can_be_replayed(make_llm):
    llm = make_llm(TOOL_STREAM, FINAL_STREAM).bind_tools([get_prediction])
    merged = None
    for chunk in llm.stream([HumanMessage("q")]):
        merged = chunk if merged is None else merged + chunk
    assert isinstance(merged, AIMessageChunk) and merged.tool_calls

    reply = llm.invoke(_replay_history(AIMessage(**merged.model_dump(exclude={"type"}))))

    assert message_content_to_text(reply.content) == "The answer is 42"


def test_after_model_normalized_message_is_still_replayable(make_llm, monkeypatch):
    monkeypatch.setattr(
        "src.agent.middleware.llm_config", lambda: LLMConfig("ollama", "u", None, "m")
    )
    base = make_llm(TOOL_STREAM, FINAL_STREAM)
    llm = base.bind_tools([get_prediction])
    ai = llm.invoke([HumanMessage("q")])

    update = TurnContext().after_model({"messages": [HumanMessage("q"), ai]}, runtime=None)
    normalized = update["messages"][0]

    assert normalized.content == [{"type": "thinking", "thinking": "need tool"}]
    assert normalized.tool_calls == ai.tool_calls
    assert normalized.additional_kwargs["metadata"]["llm_name"] == "m"
    assert normalized.response_metadata["output_version"] == "v1"
    reply = llm.invoke(_replay_history(normalized))
    assert message_content_to_text(reply.content) == "The answer is 42"
    assert _assistant_request(base)["thinking"] == "need tool"


def test_thinking_block_without_output_version_is_not_replayable():
    """Documents why normalization must keep response_metadata["output_version"]."""
    llm = ChatOllama(model="m", base_url="http://localhost:11434", output_version="v1")
    ai = AIMessage(
        content=[{"type": "thinking", "thinking": "x"}],
        tool_calls=[{"name": "get_prediction", "args": {}, "id": "t1", "type": "tool_call"}],
    )
    assert normalize_ai_message_content(ai) is not None

    with pytest.raises(ValueError, match="Unsupported message content type"):
        llm._convert_messages_to_ollama_messages(
            [HumanMessage("q"), ai, ToolMessage(content="42", tool_call_id="t1")]
        )
