"""ChatOpenAI for OpenAI-compatible servers that send a reasoning field.

LangChain's ChatOpenAI follows the official OpenAI schema and drops `reasoning`
(see langchain_openai/chat_models/base.py module docstring). This subclass
reads the field from the message or stream delta and puts it into `thinking`
content blocks.
"""

from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_openai import ChatOpenAI

from src.agent.llm.reasoning import build_content, first_reasoning


def _first_delta(chunk: dict) -> dict:
    choices = chunk.get("choices") or []
    if not choices:
        return {}
    return choices[0].get("delta") or {}


def _text(content: Any) -> str:
    return content if isinstance(content, str) else ""


class ReasoningChatOpenAI(ChatOpenAI):
    """ChatOpenAI that moves the reasoning field into content blocks."""

    def _convert_chunk_to_generation_chunk(
        self,
        chunk: dict,
        default_chunk_class: type,
        base_generation_info: dict | None,
    ) -> ChatGenerationChunk | None:
        generation = super()._convert_chunk_to_generation_chunk(
            chunk, default_chunk_class, base_generation_info
        )
        if generation is None:
            return None
        reasoning = first_reasoning(_first_delta(chunk))
        content = build_content(reasoning, _text(generation.message.content))
        message = generation.message.model_copy(update={"content": content})
        return ChatGenerationChunk(message=message, generation_info=generation.generation_info)

    def _create_chat_result(
        self,
        response: dict | Any,
        generation_info: dict | None = None,
    ) -> ChatResult:
        result = super()._create_chat_result(response, generation_info)
        data = response if isinstance(response, dict) else response.model_dump()
        choices = data.get("choices") or []
        generations: list[ChatGeneration] = []
        for generation, choice in zip(result.generations, choices, strict=False):
            reasoning = first_reasoning(choice.get("message") or {})
            message = generation.message
            if reasoning and isinstance(message, AIMessage):
                content = build_content(reasoning, _text(message.content))
                message = message.model_copy(update={"content": content})
                generation = ChatGeneration(
                    message=message, generation_info=generation.generation_info
                )
            generations.append(generation)
        generations.extend(result.generations[len(generations) :])
        return ChatResult(generations=generations, llm_output=result.llm_output)
