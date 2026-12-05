"""Resolve the active per-chat image attachment and visual XAI panels for one graph run."""

import base64
import hashlib
import io
import json
import threading
from collections import OrderedDict
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage

from src.agent.context import XAIContext
from src.agent.message_utils import message_content_to_text
from src.config.settings import settings
from src.models import instance_store, loader

IMAGE_INSTANCE_TOOL_NAMES = frozenset(
    {"get_prediction", "get_local_explanation", "explain_why_not", "explain_how_to_be_that"}
)

# A turn calls the model several times with the same attachment. Cache the encoded
# image (and the composite heatmap panel) so those calls do not re-read or re-encode it.
# Keys include the file's mtime_ns and size, so a replaced upload is never served stale.
_IMAGE_CACHE_MAX_ENTRIES = 8
_IMAGE_CACHE: OrderedDict[tuple[Any, ...], str] = OrderedDict()
_IMAGE_CACHE_LOCK = threading.Lock()

_HEATMAP_FOLLOWUP_KEYWORDS = (
    "heatmap",
    "heat map",
    "highlight",
    "attribution",
    "gefa",
    "integrated gradient",
    "integrated_gradients",
    "gradcam",
    "grad-cam",
    "saliency",
)


def compose_original_and_heatmap_image(
    original_bytes: bytes,
    heatmap_b64: str,
    *,
    left_label: str = "Original Image",
    right_label: str = "GEFA Heatmap Overlay (Red/Yellow = Highest Importance)",
    max_panel_height: int = 384,
) -> bytes:
    """Create a labeled side-by-side PNG combining the original image and GEFA heatmap overlay."""
    from PIL import Image, ImageDraw

    orig = Image.open(io.BytesIO(original_bytes)).convert("RGB")
    overlay = Image.open(io.BytesIO(base64.b64decode(heatmap_b64))).convert("RGB")

    target_h = min(max_panel_height, max(orig.height, overlay.height, 128))

    def _fit_height(img: Image.Image, height: int) -> Image.Image:
        new_w = max(1, round(img.width * (height / max(1, img.height))))
        return img.resize((new_w, height), Image.Resampling.BICUBIC)

    left_img = _fit_height(orig, target_h)
    right_img = _fit_height(overlay, target_h)

    header_h = 30
    gap = 8
    total_w = left_img.width + gap + right_img.width
    total_h = header_h + target_h

    canvas = Image.new("RGB", (total_w, total_h), color=(24, 24, 28))
    canvas.paste(left_img, (0, header_h))
    canvas.paste(right_img, (left_img.width + gap, header_h))

    draw = ImageDraw.Draw(canvas)
    draw.rectangle([(left_img.width, 0), (left_img.width + gap - 1, total_h)], fill=(60, 60, 68))
    draw.text((8, 9), left_label, fill=(245, 245, 245))
    draw.text((left_img.width + gap + 8, 9), right_label, fill=(255, 230, 140))

    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


def _extract_gefa_overlay_from_messages(
    messages: list[BaseMessage],
    last_human_index: int,
    user_text: str,
) -> tuple[str, dict[str, Any]] | None:
    """Find the GEFA overlay image returned in the current turn (or on heatmap follow-ups)."""

    def _parse_gefa_tool(msg: BaseMessage) -> tuple[str, dict[str, Any]] | None:
        if not isinstance(msg, ToolMessage):
            return None
        if msg.name not in ("get_local_explanation", "explain_why_not"):
            return None
        if not isinstance(msg.content, str):
            return None
        try:
            payload = json.loads(msg.content)
        except ValueError:
            return None
        if not isinstance(payload, dict) or payload.get("error"):
            return None
        overlay_b64 = (
            payload.get("original_overlay_b64")
            or payload.get("overlay_b64")
            or payload.get("heatmap_b64")
        )
        if not isinstance(overlay_b64, str) or len(overlay_b64) < 64:
            return None
        return overlay_b64, payload

    # 1. Always prefer a GEFA tool result produced in the current turn (after last_human_index).
    for msg in reversed(messages[last_human_index + 1 :]):
        found = _parse_gefa_tool(msg)
        if found is not None:
            return found

    # 2. On explicit follow-up questions about the heatmap, reuse the latest GEFA overlay in thread.
    lowered = user_text.lower()
    if any(kw in lowered for kw in _HEATMAP_FOLLOWUP_KEYWORDS):
        for msg in reversed(messages[:last_human_index]):
            found = _parse_gefa_tool(msg)
            if found is not None:
                return found

    return None


def get_thread_id(context: XAIContext | None) -> str | None:
    """Read the thread id from the run context; `None` when the client sent none."""
    thread_id = getattr(context, "thread_id", None)
    return thread_id if isinstance(thread_id, str) else None


def get_active_image_instance_id(context: XAIContext | None) -> str | None:
    """Resolve only a current image attachment for the run's thread."""
    thread_id = get_thread_id(context)
    if not thread_id:
        return None
    record = instance_store.get_for_thread(thread_id)
    if record is None or record.instance_type != "image":
        return None
    return record.instance_id


def active_model_is_image(model_id: str | None = None) -> bool:
    record = loader.get_by_id(model_id) if model_id else loader.get_active()
    return record is not None and record.modality == "image"


def is_known_text_only_model(model_name: str | None = None) -> bool:
    """Return True for deployed models known to be text-only (avoids 400 image round-trips)."""
    if model_name is None:
        from src.config.runtime_config import llm_config

        model_name = llm_config().agent_model
    lowered = (model_name or "").strip().lower()
    return "gpt-oss" in lowered


def _cache_get(key: tuple[Any, ...]) -> str | None:
    with _IMAGE_CACHE_LOCK:
        value = _IMAGE_CACHE.get(key)
        if value is not None:
            _IMAGE_CACHE.move_to_end(key)
        return value


def _cache_put(key: tuple[Any, ...], value: str) -> None:
    with _IMAGE_CACHE_LOCK:
        _IMAGE_CACHE[key] = value
        _IMAGE_CACHE.move_to_end(key)
        while len(_IMAGE_CACHE) > _IMAGE_CACHE_MAX_ENTRIES:
            _IMAGE_CACHE.popitem(last=False)


def _image_signature(path: Any) -> tuple[str, int, int] | None:
    """Identify the file contents cheaply; `None` when the file cannot be stat'ed."""
    try:
        stat = path.stat()
    except OSError:
        return None
    return (str(path), stat.st_mtime_ns, stat.st_size)


def _encoded_image(path: Any, signature: tuple[str, int, int]) -> str | None:
    """Base64 of the raw attachment bytes, cached per file signature."""
    key = ("raw", *signature)
    cached = _cache_get(key)
    if cached is not None:
        return cached
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    encoded = base64.b64encode(raw).decode("ascii")
    _cache_put(key, encoded)
    return encoded


def _encoded_composite(
    raw_encoded: str,
    signature: tuple[str, int, int],
    overlay_b64: str,
    right_title: str,
) -> str:
    """Base64 of the side-by-side panel, cached per file signature and overlay content."""
    overlay_sha = hashlib.sha256(overlay_b64.encode("utf-8")).hexdigest()
    key = ("composite", *signature, overlay_sha, right_title)
    cached = _cache_get(key)
    if cached is not None:
        return cached
    composite_bytes = compose_original_and_heatmap_image(
        base64.b64decode(raw_encoded),
        overlay_b64,
        left_label="Original Image",
        right_label=right_title,
    )
    encoded = base64.b64encode(composite_bytes).decode("ascii")
    _cache_put(key, encoded)
    return encoded


def with_thread_image(messages: list[BaseMessage], context: XAIContext | None) -> list[BaseMessage]:
    """Append the current chat image to the latest user message.

    ``LLM_VISION=false`` (a text-only LLM) sends only a text note about the attachment. Unset
    or true attaches the image; a provider that rejects it is handled by the retry in
    `TurnContext.wrap_model_call`.
    """
    instance_id = get_active_image_instance_id(context)
    if instance_id is None:
        return messages

    record = instance_store.get(instance_id)
    if record is None or record.instance_type != "image":
        return messages

    if settings.llm_vision is False:
        return with_attachment_unavailable_notice(messages, context)

    last_human_index = next(
        (
            index
            for index in range(len(messages) - 1, -1, -1)
            if isinstance(messages[index], HumanMessage)
        ),
        None,
    )
    if last_human_index is None:
        return messages

    signature = _image_signature(record.path)
    if signature is None:
        return messages
    raw_encoded = _encoded_image(record.path, signature)
    if raw_encoded is None:
        return messages

    message = messages[last_human_index]
    user_text = message_content_to_text(message.content)
    gefa_hit = _extract_gefa_overlay_from_messages(messages, last_human_index, user_text)

    if gefa_hit is not None:
        overlay_b64, payload = gefa_hit
        method_label = str(payload.get("method") or "gefa").upper()
        explained_cls = payload.get("expected_label") or payload.get("predicted_label") or "Target"
        right_title = f"{method_label} Heatmap ({explained_cls}: Red/Yellow = High)"
        try:
            encoded = _encoded_composite(raw_encoded, signature, overlay_b64, right_title)
            mime_type = "image/png"
            visual_note = (
                f"\n\n[Visual XAI panel attached: LEFT = original image, RIGHT = {method_label} "
                f"attribution heatmap overlay for '{explained_cls}' (red/orange/yellow = strongest "
                "positive contribution; cool/unhighlighted = weak contribution). Visually compare "
                "both panels to name the exact visible objects or parts highlighted by the heatmap "
                "when answering the user's question.]"
            )
        except Exception:
            encoded = raw_encoded
            mime_type = record.mime_type
            visual_note = ""
    else:
        encoded = raw_encoded
        mime_type = record.mime_type
        visual_note = ""

    enriched_message = message.model_copy(
        update={
            "content": [
                {"type": "text", "text": f"{user_text}{visual_note}"},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime_type};base64,{encoded}"},
                },
            ]
        }
    )
    return [*messages[:last_human_index], enriched_message, *messages[last_human_index + 1 :]]


def with_attachment_unavailable_notice(
    messages: list[BaseMessage], context: XAIContext | None
) -> list[BaseMessage]:
    """Tell a text-only retry that the chat still owns an image attachment."""
    if get_active_image_instance_id(context) is None:
        return messages

    last_human_index = next(
        (
            index
            for index in range(len(messages) - 1, -1, -1)
            if isinstance(messages[index], HumanMessage)
        ),
        None,
    )
    if last_human_index is None:
        return messages

    message = messages[last_human_index]
    text = message_content_to_text(message.content)
    notice = (
        "\n\n[An image is attached to this chat, but the conversational LLM "
        "could not inspect it. Do not claim that no image was uploaded. For an "
        "explicit image prediction or explanation request, use the appropriate "
        "image XAI tool.]"
    )
    updated_message = message.model_copy(update={"content": f"{text}{notice}"})
    return [*messages[:last_human_index], updated_message, *messages[last_human_index + 1 :]]


def is_unsupported_multimodal_error(exc: Exception) -> bool:
    """Return whether a provider explicitly rejected image-capable input."""
    message = str(exc).lower()
    unsupported_phrases = (
        "does not support image input",
        "does not support images",
        "doesn't support image input",
        "image input is not supported",
        "images are not supported",
        "multimodal input is not supported",
        "does not support multimodal",
        "doesn't support multimodal",
        "model is not multimodal",
    )
    return any(phrase in message for phrase in unsupported_phrases)
