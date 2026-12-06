import json
from collections.abc import Iterable
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage


def _stringify_reasoning_payload(payload: Any) -> str:
    if isinstance(payload, str):
        return payload.strip()

    if isinstance(payload, dict):
        if isinstance(payload.get("reasoning"), str):
            return payload["reasoning"].strip()

        summary = payload.get("summary")
        if isinstance(summary, list):
            parts = [
                item.get("text", "").strip()
                for item in summary
                if isinstance(item, dict) and isinstance(item.get("text"), str)
            ]
            return "\n\n".join(part for part in parts if part)

    if isinstance(payload, list):
        parts = [_stringify_reasoning_payload(item) for item in payload]
        return "\n\n".join(part for part in parts if part)

    return ""


def _extract_reasoning_from_block(block: dict[str, Any]) -> tuple[str, str]:
    block_type = block.get("type")

    if block_type == "thinking":
        thinking = block.get("thinking")
        if isinstance(thinking, str):
            return thinking.strip(), ""

    if block_type == "reasoning":
        return _stringify_reasoning_payload(block), ""

    if block_type in {"text", "text_delta"}:
        text = block.get("text")
        if isinstance(text, str):
            return "", text

    return "", ""


def _split_content(content: Any) -> tuple[list[str], list[str]]:
    """Reasoning parts and answer parts of message content, in order.

    A plain string counts as answer text. Parts are returned unstripped; callers join them.
    """
    if isinstance(content, str):
        return [], [content]
    reasoning_parts: list[str] = []
    text_parts: list[str] = []
    if isinstance(content, list):
        for item in content:
            if isinstance(item, str):
                text_parts.append(item)
            elif isinstance(item, dict):
                reasoning_text, answer_text = _extract_reasoning_from_block(item)
                if reasoning_text:
                    reasoning_parts.append(reasoning_text)
                if answer_text:
                    text_parts.append(answer_text)
    return reasoning_parts, text_parts


def _join(parts: Iterable[str]) -> str:
    return "\n\n".join(part for part in parts if part)


def add_llm_name_metadata(message: AIMessage, llm_name: str) -> AIMessage:
    """Attach the generation-time LLM name without mutating the message."""
    additional_kwargs = dict(message.additional_kwargs)
    metadata = dict(additional_kwargs.get("metadata") or {})
    metadata["llm_name"] = llm_name
    additional_kwargs["metadata"] = metadata
    return message.model_copy(update={"additional_kwargs": additional_kwargs})


def message_content_to_text(content: Any) -> str:
    """The visible answer text of message content; reasoning blocks are left out."""
    if isinstance(content, (str, list)):
        _, text_parts = _split_content(content)
        return _join(part.strip() for part in text_parts)
    return str(content).strip()


def normalize_ai_message_content(message: AIMessage) -> AIMessage:
    """Normalize provider reasoning into explicit thinking/text content blocks."""
    reasoning_parts, text_parts = _split_content(message.content)
    metadata_reasoning = _stringify_reasoning_payload(message.additional_kwargs.get("reasoning"))
    if metadata_reasoning:
        reasoning_parts.append(metadata_reasoning)

    normalized_reasoning = _join(reasoning_parts).strip()
    if not normalized_reasoning:
        return message

    normalized_content: list[dict[str, str]] = [
        {"type": "thinking", "thinking": normalized_reasoning},
    ]
    normalized_text = _join(text_parts).strip()
    if normalized_text:
        normalized_content.append({"type": "text", "text": normalized_text})

    return message.model_copy(update={"content": normalized_content})


IMAGE_PAYLOAD_NOTICE = "[image omitted from the model view; the user sees it in the app]"


def _omit_image_payloads(value: Any) -> Any:
    """Copy of a tool result with every `*_b64` field replaced by a short notice."""
    if isinstance(value, dict):
        return {
            key: IMAGE_PAYLOAD_NOTICE
            if isinstance(key, str) and key.endswith("_b64") and isinstance(item, str)
            else _omit_image_payloads(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_omit_image_payloads(item) for item in value]
    return value


def _is_ui_only_image(item: Any) -> bool:
    """An image_url block whose URL is not a data: URI, i.e. the UI's own attachment link."""
    if not (isinstance(item, dict) and item.get("type") == "image_url"):
        return False
    image_url = item.get("image_url")
    url = image_url.get("url") if isinstance(image_url, dict) else image_url
    return isinstance(url, str) and not url.startswith("data:")


def _text_of(item: Any) -> str:
    if isinstance(item, str):
        return item.strip()
    if isinstance(item, dict) and isinstance(item.get("text"), str):
        return item["text"].strip()
    return ""


def _strip_non_data_human_images(message: HumanMessage) -> HumanMessage:
    """Remove UI-only image_url blocks (not ``data:`` URIs) before LLM calls."""
    if not isinstance(message.content, list):
        return message

    kept = [item for item in message.content if not _is_ui_only_image(item)]
    if len(kept) == len(message.content):
        return message

    has_media = any(
        isinstance(item, dict) and item.get("type") not in {"text", "text_delta"} for item in kept
    )
    if has_media:
        return message.model_copy(update={"content": kept})

    collapsed = "\n".join(text for text in (_text_of(item) for item in kept) if text)
    return message.model_copy(update={"content": collapsed or "[image]"})


def without_image_payloads(messages: list) -> list:
    """Messages for the LLM with base64 images removed from tool results.

    Heatmaps and overlays are for the user's screen. As base64 text they can run
    past the model's context window (a 400x534 photo gave 190k tokens), so the model
    sees a notice instead. Also strips UI-only image attachment URLs from
    HumanMessages (keeping ``data:`` URIs injected by ``with_thread_image``).
    The stored messages are not changed.
    """
    result = []
    for message in messages:
        if isinstance(message, HumanMessage):
            message = _strip_non_data_human_images(message)
        elif isinstance(message, ToolMessage) and isinstance(message.content, str):
            try:
                payload = json.loads(message.content)
            except ValueError:
                payload = None
            if isinstance(payload, (dict, list)):
                cleaned = _omit_image_payloads(payload)
                if cleaned != payload:
                    message = message.model_copy(update={"content": json.dumps(cleaned)})
        result.append(message)
    return result
