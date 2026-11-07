"""Resolve the active per-chat image attachment for one graph run."""

import base64

from langchain_core.messages import BaseMessage, HumanMessage

from src.agent.context import XAIContext
from src.agent.message_utils import message_content_to_text
from src.models import instance_store, loader

IMAGE_INSTANCE_TOOL_NAMES = frozenset(
    {"get_prediction", "get_local_explanation", "explain_why_not"}
)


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


def with_thread_image(messages: list[BaseMessage], context: XAIContext | None) -> list[BaseMessage]:
    """Append the current chat image to the latest user message."""
    instance_id = get_active_image_instance_id(context)
    if instance_id is None:
        return messages

    record = instance_store.get(instance_id)
    if record is None or record.instance_type != "image":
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

    try:
        encoded = base64.b64encode(record.path.read_bytes()).decode("ascii")
    except OSError:
        return messages

    message = messages[last_human_index]
    enriched_message = message.model_copy(
        update={
            "content": [
                {"type": "text", "text": message_content_to_text(message.content)},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{record.mime_type};base64,{encoded}"},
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
