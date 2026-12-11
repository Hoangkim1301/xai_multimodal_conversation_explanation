import json
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage


def message_content_to_text(content: Any) -> str:
    """The visible answer text of message content; thinking blocks are left out."""
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        return str(content).strip()
    parts = []
    for item in content:
        if isinstance(item, str):
            parts.append(item.strip())
        elif isinstance(item, dict) and item.get("type") in {"text", "text_delta"}:
            text = item.get("text")
            if isinstance(text, str):
                parts.append(text.strip())
    return "\n\n".join(part for part in parts if part)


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
