"""ChatOllama that moves `reasoning_content` into `thinking` content blocks.

ChatOllama with `reasoning=True` puts the thinking text in
`additional_kwargs["reasoning_content"]` and leaves `content` as plain text.
The stream and the full response are converted here so the frontend and the
stored thread see the same shape as the OpenAI-compatible path.
"""

from collections.abc import AsyncIterator, Iterator

from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_ollama import ChatOllama

from src.agent.llm.reasoning import build_content

_REASONING_KEY = "reasoning_content"


def _convert_message(message: BaseMessage, *, streaming: bool) -> BaseMessage:
    reasoning = message.additional_kwargs.get(_REASONING_KEY)
    if not reasoning and not streaming:
        return message
    text = message.content if isinstance(message.content, str) else ""
    additional = {k: v for k, v in message.additional_kwargs.items() if k != _REASONING_KEY}
    content = build_content(reasoning or "", text)
    return message.model_copy(update={"content": content, "additional_kwargs": additional})


def _convert_chunk(chunk: ChatGenerationChunk) -> ChatGenerationChunk:
    message = _convert_message(chunk.message, streaming=True)
    return ChatGenerationChunk(message=message, generation_info=chunk.generation_info)


def _convert_result(result: ChatResult) -> ChatResult:
    generations = []
    for generation in result.generations:
        message = _convert_message(generation.message, streaming=False)
        generations.append(
            ChatGeneration(message=message, generation_info=generation.generation_info)
        )
    return ChatResult(generations=generations, llm_output=result.llm_output)


class ReasoningChatOllama(ChatOllama):
    """ChatOllama that returns reasoning as thinking content blocks."""

    def _stream(
        self, messages, stop=None, run_manager=None, **kwargs
    ) -> Iterator[ChatGenerationChunk]:
        for chunk in super()._stream(messages, stop=stop, run_manager=run_manager, **kwargs):
            yield _convert_chunk(chunk)

    async def _astream(
        self, messages, stop=None, run_manager=None, **kwargs
    ) -> AsyncIterator[ChatGenerationChunk]:
        async for chunk in super()._astream(
            messages, stop=stop, run_manager=run_manager, **kwargs
        ):
            yield _convert_chunk(chunk)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        result = super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        return _convert_result(result)

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        result = await super()._agenerate(messages, stop=stop, run_manager=run_manager, **kwargs)
        return _convert_result(result)
