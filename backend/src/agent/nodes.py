import json

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.types import StreamWriter
from openai import OpenAI

from src.agent.llm_factory import create_llm
from src.agent.message_utils import (
    add_llm_name_metadata,
    build_ai_message_from_openai_payload,
    message_content_to_text,
    normalize_ai_message_content,
)
from src.agent.model_routing import (
    build_runtime_model_catalog,
    resolve_model_for_state,
)
from src.agent.state import AgentState
from src.agent.thread_context import (
    IMAGE_INSTANCE_TOOL_NAMES,
    active_model_is_image,
    get_active_image_instance_id,
    is_unsupported_multimodal_error,
    with_attachment_unavailable_notice,
    with_thread_image,
)
from src.agent.tools.registry import TOOLS, bind_tools
from src.config.prompts import build_system_prompt
from src.config.runtime_config import llm_config

_create_llm = create_llm


def _serialize_message_for_openai(message: BaseMessage) -> dict | None:
    # Tool result messages must be forwarded so the model can read the tool output.
    if isinstance(message, ToolMessage):
        return {
            "role": "tool",
            "content": str(message.content),
            "tool_call_id": message.tool_call_id,
        }

    role_map = {
        "system": "system",
        "human": "user",
        "ai": "assistant",
    }
    role = role_map.get(message.type)
    if role is None:
        return None

    content = (
        message.content
        if role == "user" and isinstance(message.content, list)
        else message_content_to_text(message.content)
    )
    serialized: dict = {
        "role": role,
        "content": content,
    }
    # Include tool_calls so the API can match this turn to the following ToolMessage.
    if hasattr(message, "tool_calls") and message.tool_calls:
        serialized["tool_calls"] = [
            {
                "id": tc["id"],
                "type": "function",
                "function": {
                    "name": tc["name"],
                    "arguments": json.dumps(tc["args"]),
                },
            }
            for tc in message.tool_calls
        ]
    return serialized


def _invoke_openai_compatible(messages: list[BaseMessage]) -> AIMessage:
    if not llm_config().api_key:
        raise ValueError("LLM_API_KEY is required when LLM_PROVIDER is openai-compatible")

    client = OpenAI(
        base_url=llm_config().base_url,
        api_key=llm_config().api_key,
    )
    serialized_messages = [
        payload
        for message in messages
        if (payload := _serialize_message_for_openai(message)) is not None
    ]
    openai_tools = [convert_to_openai_tool(t) for t in TOOLS]
    response = client.chat.completions.create(
        model=llm_config().agent_model,
        messages=serialized_messages,
        tools=openai_tools,
        tool_choice="auto",
    )
    choice_message = response.choices[0].message

    # Build AIMessage reasoning extraction is handled by build_ai_message_from_openai_payload
    # (preserves <think> blocks / reasoning fields from providers like DeepSeek-R1)
    ai_message = build_ai_message_from_openai_payload(choice_message.model_dump())

    # Attach tool calls to the AIMessage so LangGraph's tools_condition can route correctly
    raw_tool_calls = choice_message.tool_calls or []
    if raw_tool_calls:
        tool_calls = [
            {
                "id": tc.id,
                "name": tc.function.name,
                "args": json.loads(tc.function.arguments),
                "type": "tool_call",
            }
            for tc in raw_tool_calls
        ]
        return ai_message.model_copy(update={"tool_calls": tool_calls})

    return ai_message


def call_model(state: AgentState, config: RunnableConfig, writer: StreamWriter) -> dict:
    """Single LLM node: prepend system prompt and call the model.

    Emits step events to the frontend via StreamWriter:
    - "analyzing" before LLM call
    - "tool_selected" after LLM returns if tool_calls present

    Returns a dict with the assistant response appended to `messages`.
    MessagesState's reducer merges this list into the existing history.
    """
    # Emit analyzing step immediately (before LLM call blocks)
    writer({"ns": "step", "data": {"step": "analyzing", "label": "Analyzing your query..."}})

    model_catalog = build_runtime_model_catalog()
    base_messages = [
        SystemMessage(content=build_system_prompt(model_catalog)),
        *state["messages"],
    ]
    messages = with_thread_image(base_messages, config)
    provider = llm_config().provider.lower().strip()
    llm = None

    try:
        if provider in {"openai", "openai-compatible", "openai_compatible"}:
            response = _invoke_openai_compatible(messages)
        else:
            llm = bind_tools(create_llm())
            response = llm.invoke(messages)
    except Exception as exc:
        if not is_unsupported_multimodal_error(exc):
            raise
        fallback_messages = with_attachment_unavailable_notice(base_messages, config)
        if provider in {"openai", "openai-compatible", "openai_compatible"}:
            response = _invoke_openai_compatible(fallback_messages)
        else:
            response = llm.invoke(fallback_messages)

    # After LLM returns Ã¢â‚¬â€ emit tool_selected if the model chose a tool
    response = add_llm_name_metadata(response, llm_config().agent_model)
    if response.tool_calls:
        tool_names = [tc["name"] for tc in response.tool_calls]
        first_tool = tool_names[0]
        writer(
            {
                "ns": "step",
                "data": {
                    "step": "tool_selected",
                    "label": f"Using: {first_tool}",
                    "tool": first_tool,
                },
            }
        )
        response = normalize_ai_message_content(response)
    else:
        response = normalize_ai_message_content(response)
    last_input = state.get("messages", [])[-1] if state.get("messages") else None
    reset_model = isinstance(last_input, HumanMessage)
    return {
        "messages": [response],
        "model_catalog": model_catalog,
        "selected_model_id": None if reset_model else state.get("selected_model_id"),
    }


def route_model_selection(state: AgentState, config: RunnableConfig, writer: StreamWriter) -> dict:
    """Compatibility wrapper for deterministic model resolution."""
    return resolve_model_for_state(state)


def validate_tool_args(state: AgentState, config: RunnableConfig | None = None) -> dict:
    """Validate tool calls and require a chat attachment for image-model requests."""
    from src.conv.function_spec import FUNCTION_SPECS
    from src.conv.validator import validate_args

    last_message = state["messages"][-1] if state["messages"] else None
    if not isinstance(last_message, AIMessage) or not last_message.tool_calls:
        return {"validation_ok": True, "missing_args_info": None}

    routing = resolve_model_for_state(state)
    if not routing.get("routing_ok"):
        try:
            legacy_image_model = active_model_is_image()
        except TypeError:
            legacy_image_model = False
        if legacy_image_model:
            routing = {**routing, "routing_ok": True}

    selected_model_id = routing.get("selected_model_id")
    try:
        active_image_model = active_model_is_image(selected_model_id)
    except TypeError:  # compatibility with legacy test doubles
        active_image_model = active_model_is_image()
    active_image_id = get_active_image_instance_id(config or {})
    missing_info = []
    all_valid = True

    for tool_call in last_message.tool_calls:
        tool_name = tool_call["name"]
        spec = FUNCTION_SPECS.get(tool_name)
        if spec is None:
            continue

        provided_args = tool_call.get("args", {})
        if active_image_model and tool_name in IMAGE_INSTANCE_TOOL_NAMES:
            if active_image_id is None:
                result = validate_args(provided_args, tool_name)
                missing_args = [name for name in result.missing_args if name != "instance"]
                missing_args.append("chat_image")
                missing_info.append(
                    {
                        "tool_name": tool_name,
                        "missing_args": missing_args,
                        "missing_attachment": True,
                        "suggestion": (
                            "Attach an image in the chat input before asking for image XAI."
                        ),
                    }
                )
                all_valid = False
                continue
            provided_args = {
                **provided_args,
                "instance": {"instance_id": active_image_id},
            }

        result = validate_args(provided_args, tool_name)
        if not result.valid:
            all_valid = False
            if result.missing_args:
                missing_info.append(
                    {
                        "tool_name": tool_name,
                        "missing_args": result.missing_args,
                        "suggestion": (
                            "Please provide the missing parameter(s): "
                            f"{', '.join(result.missing_args)}"
                        ),
                    }
                )
            if result.type_errors:
                missing_info.append(
                    {
                        "tool_name": tool_name,
                        "type_errors": result.type_errors,
                        "suggestion": f"Please fix: {'; '.join(result.type_errors)}",
                    }
                )

    return {
        **routing,
        "validation_ok": all_valid,
        "missing_args_info": missing_info if missing_info else None,
    }


def clarify_missing_args(state: AgentState) -> dict:
    """Generate a clarification question for missing tool arguments.

    Uses the LLM to produce a natural question asking the user for
    the missing information, rather than a raw error message.
    """
    if state.get("routing_ok") is False:
        candidates = state.get("routing_candidates") or []
        if candidates:
            lines = ["I found multiple plausible models for that request:"]
            for index, candidate in enumerate(candidates, start=1):
                name = candidate.get("name", candidate.get("model_id", f"Model {index}"))
                modality = candidate.get("modality") or "unknown modality"
                dataset_name = candidate.get("dataset_name") or "unknown dataset"
                reason = candidate.get("reason") or "metadata looks relevant"
                lines.append(
                    f"{index}. {name} ({modality}, dataset: {dataset_name}) Ã¢â‚¬â€ {reason}"
                )
            lines.append("Which one should I use?")
            return {
                "messages": [
                    add_llm_name_metadata(
                        AIMessage(content="\n".join(lines)), llm_config().agent_model
                    )
                ]
            }

    missing_info = state.get("missing_args_info") or []
    if any(item.get("missing_attachment") for item in missing_info):
        return {
            "messages": [
                add_llm_name_metadata(
                    AIMessage(
                        content=(
                            "Attach an image in the chat input, then ask your image XAI "
                            "question again."
                        )
                    ),
                    llm_config().agent_model,
                )
            ]
        }
    if not missing_info:
        return {
            "messages": [
                add_llm_name_metadata(
                    AIMessage(
                        content=(
                            "I need some additional information to answer your question. "
                            "Could you please provide more details?"
                        )
                    ),
                    llm_config().agent_model,
                )
            ]
        }

    # Build a prompt for the LLM to generate the clarification question
    details = []
    for item in missing_info:
        tool_name = item.get("tool_name", "unknown")
        missing = item.get("missing_args", [])
        type_errs = item.get("type_errors", [])
        if missing:
            details.append(f"- For `{tool_name}`: I still need the value of: {', '.join(missing)}")
        if type_errs:
            details.append(f"- For `{tool_name}`: I need you to fix: {'; '.join(type_errs)}")

    details_text = "\n".join(details)

    # Use LLM to generate a natural question
    try:
        llm = _create_llm()
        response = (
            llm.invoke(
                [
                    SystemMessage(
                        content="You are a helpful AI assistant. The user asked a question but "
                        "some required information is missing. Generate a concise, "
                        "natural question asking the user to provide the missing "
                        "information. Do NOT include any tool calls Ã¢â‚¬â€ just ask clearly."
                    ),
                    HumanMessage(
                        content=f"The following information is needed:\n{details_text}\n\n"
                        f"Ask the user nicely to provide the missing values."
                    ),
                ]
            )
            if hasattr(llm, "invoke")
            else llm
        )
        return {"messages": [add_llm_name_metadata(response, llm_config().agent_model)]}
    except Exception:
        # Fallback: generate a simple question without LLM
        return {
            "messages": [
                add_llm_name_metadata(
                    AIMessage(
                        content=f"I need a bit more information to answer that:\n\n{details_text}"
                    ),
                    llm_config().agent_model,
                )
            ]
        }
