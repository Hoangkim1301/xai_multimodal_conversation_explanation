from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_ollama import ChatOllama
from src.agent.llm.ollama_chat import ReasoningChatOllama
from src.agent.llm.reasoning import text_block, thinking_block


def make_llm():
    return ReasoningChatOllama(model="gpt-oss:120b", base_url="http://localhost:11434")


def test_stream_moves_reasoning_content_into_one_thinking_block(monkeypatch):  # Review focus 2
    chunks = [
        ChatGenerationChunk(
            message=AIMessageChunk(content="", additional_kwargs={"reasoning_content": "Plan "})
        ),
        ChatGenerationChunk(
            message=AIMessageChunk(content="", additional_kwargs={"reasoning_content": "done."})
        ),
        ChatGenerationChunk(message=AIMessageChunk(content="51")),
    ]
    monkeypatch.setattr(ChatOllama, "_stream", lambda self, *a, **k: iter(chunks))

    out = list(make_llm()._stream([]))
    total = out[0].message
    for generation in out[1:]:
        total = total + generation.message

    assert total.content == [thinking_block("Plan done."), text_block("51")]
    assert "reasoning_content" not in total.additional_kwargs


def test_stream_without_reasoning_keeps_text(monkeypatch):  # Review focus 1
    chunks = [ChatGenerationChunk(message=AIMessageChunk(content="51"))]
    monkeypatch.setattr(ChatOllama, "_stream", lambda self, *a, **k: iter(chunks))

    out = list(make_llm()._stream([]))

    assert out[0].message.content == [text_block("51")]


async def test_astream_moves_reasoning_content(monkeypatch):  # Review focus 2
    async def fake_astream(self, *args, **kwargs):
        yield ChatGenerationChunk(
            message=AIMessageChunk(content="", additional_kwargs={"reasoning_content": "Plan."})
        )
        yield ChatGenerationChunk(message=AIMessageChunk(content="51"))

    monkeypatch.setattr(ChatOllama, "_astream", fake_astream)

    out = [chunk async for chunk in make_llm()._astream([])]

    assert out[0].message.content == [thinking_block("Plan.")]
    assert out[1].message.content == [text_block("51")]


def test_generate_moves_reasoning_when_present(monkeypatch):
    message = AIMessage(content="51", additional_kwargs={"reasoning_content": "17*3"})
    monkeypatch.setattr(
        ChatOllama,
        "_generate",
        lambda self, *a, **k: ChatResult(generations=[ChatGeneration(message=message)]),
    )

    result = make_llm()._generate([])

    assert result.generations[0].message.content == [thinking_block("17*3"), text_block("51")]


def test_generate_without_reasoning_keeps_plain_content(monkeypatch):  # Review focus 1
    message = AIMessage(content="51")
    monkeypatch.setattr(
        ChatOllama,
        "_generate",
        lambda self, *a, **k: ChatResult(generations=[ChatGeneration(message=message)]),
    )

    result = make_llm()._generate([])

    assert result.generations[0].message.content == "51"
