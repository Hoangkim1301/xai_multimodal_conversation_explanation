"""Resolve the active per-chat image attachment for one graph run."""

import base64
from collections.abc import Mapping

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from src.agent.message_utils import message_content_to_text
from src.agent.state import AgentState
from src.models import instance_store, loader

IMAGE_INSTANCE_TOOL_NAMES = frozenset(
    {"get_prediction", "get_local_explanation", "explain_why_not"}
)


def get_thread_id(config: RunnableConfig) -> str | None:
    """Read the trusted LangGraph thread id supplied with this run."""
    configurable = config.get("configurable", {})
    if not isinstance(configurable, Mapping):
        return None
    thread_id = configurable.get("xai_thread_id")
    return thread_id if isinstance(thread_id, str) else None


def get_active_image_instance_id(config: RunnableConfig) -> str | None:
    """Resolve only a current image attachment for the configured thread."""
    thread_id = get_thread_id(config)
    if not thread_id:
        return None
    record = instance_store.get_for_thread(thread_id)
    if record is None or record.instance_type != "image":
        return None
    return record.instance_id


def active_model_is_image(model_id: str | None = None) -> bool:
    record = loader.get_by_id(model_id) if model_id else loader.get_active()
    return record is not None and record.modality == "image"


def inject_active_image_instance(state: AgentState, config: RunnableConfig) -> AgentState:
    """Copy the latest image id into image-tool calls without mutating graph state."""
    selected_model_id = state.get("selected_model_id")
    if not (
        active_model_is_image(selected_model_id) if selected_model_id else active_model_is_image()
    ):
        return state

    instance_id = get_active_image_instance_id(config)
    if instance_id is None:
        return state

    messages = state.get("messages", [])
    last_message = messages[-1] if messages else None
    if not isinstance(last_message, AIMessage) or not last_message.tool_calls:
        return state

    changed = False
    tool_calls = []
    for tool_call in last_message.tool_calls:
        if tool_call.get("name") not in IMAGE_INSTANCE_TOOL_NAMES:
            tool_calls.append(tool_call)
            continue
        changed = True
        tool_args = {
            **tool_call.get("args", {}),
            "instance": {"instance_id": instance_id},
        }
        tool_calls.append({**tool_call, "args": tool_args})

    if not changed:
        return state
    updated_message = last_message.model_copy(update={"tool_calls": tool_calls})
    return {**state, "messages": [*messages[:-1], updated_message]}


def with_thread_image(messages: list[BaseMessage], config: RunnableConfig) -> list[BaseMessage]:
    """Append the current chat image to the latest user message."""
    instance_id = get_active_image_instance_id(config)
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
    messages: list[BaseMessage], config: RunnableConfig
) -> list[BaseMessage]:
    """Tell a text-only retry that the chat still owns an image attachment."""
    if get_active_image_instance_id(config) is None:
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
