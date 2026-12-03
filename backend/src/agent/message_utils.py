import json
import re
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

_THINK_PATTERN = re.compile(r"<think>([\s\S]*?)</think>", re.IGNORECASE)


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
        reasoning = _stringify_reasoning_payload(block)
        return reasoning, ""

    if block_type in {"text", "text_delta"}:
        text = block.get("text")
        if isinstance(text, str):
            return "", text

    return "", ""


def add_llm_name_metadata(message: AIMessage, llm_name: str) -> AIMessage:
    """Attach the generation-time LLM name without mutating the message."""
    additional_kwargs = dict(message.additional_kwargs)
    metadata = dict(additional_kwargs.get("metadata") or {})
    metadata["llm_name"] = llm_name
    additional_kwargs["metadata"] = metadata
    return message.model_copy(update={"additional_kwargs": additional_kwargs})


def message_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return _THINK_PATTERN.sub("", content).strip()

    if isinstance(content, list):
        text_parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                text_parts.append(_THINK_PATTERN.sub("", item).strip())
                continue

            if not isinstance(item, dict):
                continue

            _, answer_text = _extract_reasoning_from_block(item)
            if answer_text:
                text_parts.append(answer_text.strip())

        return "\n\n".join(part for part in text_parts if part)

    return str(content).strip()


def normalize_ai_message_content(message: AIMessage) -> AIMessage:
    """Normalize provider reasoning into explicit thinking/text content blocks."""
    reasoning_parts: list[str] = []
    text_parts: list[str] = []

    content = message.content
    if isinstance(content, list):
        for item in content:
            if isinstance(item, str):
                text_parts.append(item)
                continue

            if not isinstance(item, dict):
                continue

            reasoning_text, answer_text = _extract_reasoning_from_block(item)
            if reasoning_text:
                reasoning_parts.append(reasoning_text)
            if answer_text:
                text_parts.append(answer_text)

    elif isinstance(content, str):
        think_matches = _THINK_PATTERN.findall(content)
        if think_matches:
            reasoning_parts.extend(match.strip() for match in think_matches if match.strip())
            answer_text = _THINK_PATTERN.sub("", content).strip()
            if answer_text:
                text_parts.append(answer_text)
        else:
            text_parts.append(content)

    metadata_reasoning = _stringify_reasoning_payload(message.additional_kwargs.get("reasoning"))
    if metadata_reasoning:
        reasoning_parts.append(metadata_reasoning)

    direct_reasoning = _stringify_reasoning_payload(getattr(message, "reasoning", ""))
    if direct_reasoning:
        reasoning_parts.append(direct_reasoning)

    normalized_reasoning = "\n\n".join(part for part in reasoning_parts if part).strip()

    if not normalized_reasoning:
        return message

    normalized_content: list[dict[str, str]] = [
        {"type": "thinking", "thinking": normalized_reasoning},
    ]

    normalized_text = "\n\n".join(part for part in text_parts if part).strip()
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


def _strip_non_data_human_images(message: HumanMessage) -> HumanMessage:
    """Remove UI-only image_url blocks (not ``data:`` URIs) before LLM calls."""
    if not isinstance(message.content, list):
        return message

    kept: list[Any] = []
    removed = False
    for item in message.content:
        if isinstance(item, dict) and item.get("type") == "image_url":
            image_url = item.get("image_url")
            url = image_url.get("url") if isinstance(image_url, dict) else image_url
            if isinstance(url, str) and not url.startswith("data:"):
                removed = True
                continue
        kept.append(item)

    if not removed:
        return message

    has_media = any(
        isinstance(item, dict) and item.get("type") not in {"text", "text_delta"} for item in kept
    )
    if not has_media:
        text_parts = []
        for item in kept:
            if isinstance(item, str):
                if item.strip():
                    text_parts.append(item.strip())
            elif (
                isinstance(item, dict)
                and isinstance(item.get("text"), str)
                and item["text"].strip()
            ):
                text_parts.append(item["text"].strip())
        collapsed = "\n".join(text_parts) if text_parts else "[image]"
        return message.model_copy(update={"content": collapsed})

    return message.model_copy(update={"content": kept})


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
