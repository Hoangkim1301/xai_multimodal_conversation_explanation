"""Turn agent state into Slack-ready text and images (no Slack or LangGraph imports)."""

from __future__ import annotations

import base64
import binascii
import json
import re
from typing import Any

# Same preference order as the web UI (frontend LocalExplanation.jsx).
IMAGE_KEY_PREFERENCE = ("original_overlay_b64", "overlay_b64", "heatmap_b64")
MAX_SLACK_CHARS = 3500


def message_text(message: dict[str, Any]) -> str:
    """Return the visible text of a message whose content is a string or content blocks."""
    content = message.get("content", "")
    if isinstance(content, str):
        return content.strip()
    parts = [
        block.get("text", "")
        for block in content
        if isinstance(block, dict) and block.get("type") == "text"
    ]
    return "\n".join(part for part in parts if part).strip()


def new_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the messages produced after the last human message."""
    last_human = max(
        (i for i, m in enumerate(messages) if m.get("type") == "human"), default=-1
    )
    return messages[last_human + 1 :]


def final_reply(messages: list[dict[str, Any]]) -> str:
    """Return the text of the last AI message that has any, or an empty string."""
    for message in reversed(messages):
        if message.get("type") == "ai":
            text = message_text(message)
            if text:
                return text
    return ""


def _decode(value: str) -> bytes | None:
    if value.startswith("data:"):
        value = value.partition(",")[2]
    try:
        return base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        return None


def _find_image(node: Any) -> bytes | None:
    if isinstance(node, dict):
        for key in IMAGE_KEY_PREFERENCE:
            value = node.get(key)
            if isinstance(value, str) and value:
                data = _decode(value)
                if data:
                    return data
        for key, value in node.items():
            if key.endswith("_b64") and isinstance(value, str) and value:
                data = _decode(value)
                if data:
                    return data
        for value in node.values():
            found = _find_image(value)
            if found:
                return found
    elif isinstance(node, list):
        for item in node:
            found = _find_image(item)
            if found:
                return found
    return None


def tool_images(messages: list[dict[str, Any]]) -> list[tuple[str, bytes]]:
    """Return one ``(tool_name, png_bytes)`` per tool message that carries an image."""
    images: list[tuple[str, bytes]] = []
    for message in messages:
        if message.get("type") != "tool":
            continue
        content = message.get("content")
        if not isinstance(content, str):
            continue
        try:
            payload = json.loads(content)
        except json.JSONDecodeError:
            continue
        data = _find_image(payload)
        if data:
            images.append((str(message.get("name") or "explanation"), data))
    return images


def to_slack_mrkdwn(text: str) -> str:
    """Convert the common GitHub-markdown constructs to Slack mrkdwn."""
    text = re.sub(r"^#{1,6}\s+(.*)$", r"*\1*", text, flags=re.MULTILINE)
    text = re.sub(r"\*\*(.+?)\*\*", r"*\1*", text)
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"<\2|\1>", text)
    return text


def split_text(text: str, limit: int = MAX_SLACK_CHARS) -> list[str]:
    """Split text into chunks of at most ``limit`` characters, preferring line breaks."""
    chunks: list[str] = []
    current = ""
    for line in text.splitlines(keepends=True):
        while len(line) > limit:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(line[:limit])
            line = line[limit:]
        if len(current) + len(line) > limit:
            chunks.append(current)
            current = ""
        current += line
    if current.strip():
        chunks.append(current)
    return chunks


def strip_mention(text: str, bot_user_id: str) -> str:
    """Remove ``<@BOT>`` mentions from a message."""
    return re.sub(rf"<@{re.escape(bot_user_id)}>", "", text).strip()
