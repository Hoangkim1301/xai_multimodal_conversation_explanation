"""Unit tests for XAIToolGuard: each tool call is checked in code before it runs."""

import json
import logging

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphInterrupt
from langgraph.prebuilt.tool_node import ToolCallRequest
from src.agent import middleware as mw
from src.agent import model_routing
from src.agent.middleware import MAX_REJECTED_TOOL_CALLS, XAIToolGuard

IRIS_INSTANCE = {
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2,
}


def _tc(name: str, args: dict, call_id: str = "c1") -> dict:
    return {"id": call_id, "name": name, "args": args, "type": "tool_call"}


def _request(
    call: dict,
    messages: list,
    active_image_id: str | None = None,
    model_catalog: list | None = None,
) -> ToolCallRequest:
    state = {"messages": messages, "active_image_id": active_image_id}
    if model_catalog is not None:
        state["model_catalog"] = model_catalog
    return ToolCallRequest(tool_call=call, tool=None, state=state, runtime=None)


class _Handler:
    """Stands in for the real tool executor and records what it was asked to run."""

    def __init__(self):
        self.calls: list[dict] = []

    def __call__(self, request: ToolCallRequest) -> ToolMessage:
        self.calls.append(request.tool_call)
        return ToolMessage(
            content=json.dumps({"ok": True, "args": request.tool_call["args"]}),
            tool_call_id=request.tool_call["id"],
            name=request.tool_call["name"],
        )


def _routing(monkeypatch, **routing) -> None:
    base = {"routing_ok": True, "selected_model_id": None, "routing_reason": ""}
    monkeypatch.setattr(mw, "resolve_model_for_state", lambda state: {**base, **routing})


def _payload(message: ToolMessage) -> dict:
    return json.loads(message.content)


def test_invalid_args_are_not_executed(monkeypatch):
    _routing(monkeypatch)
    # Hermetic: the fallback model must not be an image model, or the refusal is
    # missing chat_image instead of the missing argument under test.
    monkeypatch.setattr(mw, "active_model_is_image", lambda model_id=None: False)
    call = _tc("get_prediction", {})
    handler = _Handler()

    result = XAIToolGuard().wrap_tool_call(
        _request(
            call, [HumanMessage(content="Predict."), AIMessage(content="", tool_calls=[call])]
        ),
        handler,
    )

    assert handler.calls == []
    assert result.tool_call_id == "c1"
    assert _payload(result)["status"] == "not_executed"
    assert "instance" in _payload(result)["missing_args"]


def test_model_conflict_is_not_executed(monkeypatch):
    _routing(
        monkeypatch,
        routing_ok=False,
        routing_reason="The same turn requested multiple models.",
    )
    call = _tc("get_prediction", {"instance": IRIS_INSTANCE})
    handler = _Handler()

    result = XAIToolGuard().wrap_tool_call(
        _request(
            call, [HumanMessage(content="Predict."), AIMessage(content="", tool_calls=[call])]
        ),
        handler,
    )

    assert handler.calls == []
    payload = _payload(result)
    assert payload["status"] == "not_executed"
    assert payload["reason"] == "The same turn requested multiple models."


def test_valid_call_gets_model_id_and_model_used(monkeypatch):
    _routing(monkeypatch, selected_model_id="m1")
    monkeypatch.setattr(
        mw,
        "build_runtime_model_catalog",
        lambda _ids=None: [
            {"model_id": "m1", "name": "Iris", "modality": "tabular", "model_type": "classifier"}
        ],
    )
    call = _tc("get_prediction", {"instance": IRIS_INSTANCE})
    handler = _Handler()

    result = XAIToolGuard().wrap_tool_call(
        _request(
            call, [HumanMessage(content="Predict."), AIMessage(content="", tool_calls=[call])]
        ),
        handler,
    )

    assert handler.calls[0]["args"]["model_id"] == "m1"
    assert _payload(result)["model_used"] == {
        "model_id": "m1",
        "name": "Iris",
        "modality": "tabular",
        "model_type": "classifier",
    }


def test_model_used_passes_non_json_results_through(monkeypatch):
    """A non-JSON tool result, or a model missing from the catalog, is untouched."""
    monkeypatch.setattr(
        mw,
        "build_runtime_model_catalog",
        lambda _ids=None: [{"model_id": "m1", "name": "Iris", "modality": "tabular"}],
    )
    non_json = ToolMessage(content="plain text result", tool_call_id="c1", name="get_prediction")
    unknown_model = ToolMessage(
        content=json.dumps({"ok": True}), tool_call_id="c1", name="get_prediction"
    )

    assert mw._attach_model_used(non_json, "m1") is non_json
    assert mw._attach_model_used(unknown_model, "missing-id") is unknown_model


def test_model_switch_across_ai_messages_in_one_turn_routes_not_refuses(monkeypatch):
    """Spec §11 routing documentation: the guard refuses two models inside ONE AI
    message, but a switch across two AI messages in the same turn routes the later
    call to its own model.  ``single_model_per_turn`` scores this behavior."""
    monkeypatch.setattr(
        model_routing,
        "build_runtime_model_catalog",
        lambda _ids=None: [
            {"model_id": "m1", "name": "First", "modality": "tabular"},
            {"model_id": "m2", "name": "Second", "modality": "tabular"},
        ],
    )
    monkeypatch.setattr(model_routing.loader, "get_active", lambda: None)
    call_a = _tc("get_prediction", {"model_id": "m1", "instance": IRIS_INSTANCE}, "c-a")
    call_b = _tc("get_prediction", {"model_id": "m2", "instance": IRIS_INSTANCE}, "c-b")
    state = {
        "messages": [
            HumanMessage(content="Predict."),
            AIMessage(content="", tool_calls=[call_a]),
            ToolMessage(content="{}", tool_call_id="c-a", name="get_prediction"),
            AIMessage(content="", tool_calls=[call_b]),
        ]
    }

    routed = mw.resolve_model_for_state(state)
    assert routed["routing_ok"] is True
    assert routed["selected_model_id"] == "m2"

    same_message = mw.resolve_model_for_state(
        {
            "messages": [
                HumanMessage(content="Predict."),
                AIMessage(content="", tool_calls=[call_a, call_b]),
            ]
        }
    )
    assert same_message["routing_ok"] is False
    assert same_message["selected_model_id"] is None


def test_image_tool_without_attachment_is_not_executed(monkeypatch):
    _routing(monkeypatch, selected_model_id="img-model")
    monkeypatch.setattr(mw, "active_model_is_image", lambda model_id=None: True)
    call = _tc("get_prediction", {"instance": {"pixels": [0]}})
    handler = _Handler()

    result = XAIToolGuard().wrap_tool_call(
        _request(
            call, [HumanMessage(content="Predict."), AIMessage(content="", tool_calls=[call])]
        ),
        handler,
    )

    assert handler.calls == []
    assert _payload(result)["missing_args"] == ["chat_image"]


def test_image_tool_gets_the_attached_instance(monkeypatch):
    _routing(monkeypatch, selected_model_id="img-model")
    monkeypatch.setattr(mw, "active_model_is_image", lambda model_id=None: True)
    call = _tc("get_prediction", {"instance": {"instance_id": "from-client"}})
    handler = _Handler()

    XAIToolGuard().wrap_tool_call(
        _request(
            call,
            [HumanMessage(content="Predict."), AIMessage(content="", tool_calls=[call])],
            active_image_id="img-1",
        ),
        handler,
    )

    assert handler.calls[0]["args"]["instance"] == {"instance_id": "img-1"}


def test_after_repeated_rejections_the_model_is_told_to_stop(monkeypatch):
    _routing(monkeypatch)
    call = _tc("get_prediction", {}, "c_new")
    earlier = [
        ToolMessage(
            content=json.dumps({"status": "not_executed", "tool": "get_prediction"}),
            tool_call_id=f"c_old_{index}",
            name="get_prediction",
        )
        for index in range(MAX_REJECTED_TOOL_CALLS)
    ]
    messages = [
        HumanMessage(content="Predict."),
        *earlier,
        AIMessage(content="", tool_calls=[call]),
    ]
    handler = _Handler()

    result = XAIToolGuard().wrap_tool_call(_request(call, messages), handler)

    assert handler.calls == []
    assert "Do not call tools again" in _payload(result)["instruction"]


def test_bare_get_model_performance_call_is_executed(monkeypatch):
    """metric defaults to "all" in the tool, so omitting it must not be refused."""
    _routing(monkeypatch, selected_model_id="m1")
    monkeypatch.setattr(mw, "build_runtime_model_catalog", lambda _ids=None: [])
    call = _tc("get_model_performance", {})
    handler = _Handler()

    result = XAIToolGuard().wrap_tool_call(
        _request(
            call,
            [HumanMessage(content="How good is it?"), AIMessage(content="", tool_calls=[call])],
        ),
        handler,
    )

    assert handler.calls[0]["args"] == {"model_id": "m1"}
    assert _payload(result).get("status") != "not_executed"


def test_empty_instance_on_a_non_image_model_is_not_executed(monkeypatch):
    _routing(monkeypatch, selected_model_id="m1")
    monkeypatch.setattr(mw, "active_model_is_image", lambda model_id=None: False)
    call = _tc("get_prediction", {"instance": {}})
    handler = _Handler()

    result = XAIToolGuard().wrap_tool_call(
        _request(
            call, [HumanMessage(content="Predict."), AIMessage(content="", tool_calls=[call])]
        ),
        handler,
    )

    assert handler.calls == []
    assert _payload(result)["status"] == "not_executed"
    assert any("instance" in err for err in _payload(result)["type_errors"])


def test_below_the_rejection_cap_the_model_gets_the_normal_instruction(monkeypatch):
    _routing(monkeypatch)
    monkeypatch.setattr(mw, "active_model_is_image", lambda model_id=None: False)
    call = _tc("get_prediction", {}, "c_new")
    earlier = [
        ToolMessage(
            content=json.dumps({"status": "not_executed", "tool": "get_prediction"}),
            tool_call_id=f"c_old_{index}",
            name="get_prediction",
        )
        for index in range(MAX_REJECTED_TOOL_CALLS - 1)
    ]
    messages = [
        HumanMessage(content="Predict."),
        *earlier,
        AIMessage(content="", tool_calls=[call]),
    ]

    result = XAIToolGuard().wrap_tool_call(_request(call, messages), _Handler())

    assert "Do not call tools again" not in _payload(result)["instruction"]


def test_tool_without_a_function_spec_still_runs_and_warns_once(monkeypatch, caplog):
    """A tool outside FUNCTION_SPECS skips argument validation but is not refused."""
    _routing(monkeypatch)
    monkeypatch.setattr(mw, "_warned_unspecified_tools", set())
    handler = _Handler()
    guard = XAIToolGuard()

    with caplog.at_level(logging.WARNING, logger=mw.__name__):
        for call_id in ("c1", "c2"):
            call = _tc("unlisted_tool", {"anything": 1}, call_id)
            guard.wrap_tool_call(
                _request(
                    call, [HumanMessage(content="Go."), AIMessage(content="", tool_calls=[call])]
                ),
                handler,
            )

    assert [call["name"] for call in handler.calls] == ["unlisted_tool", "unlisted_tool"]
    assert handler.calls[0]["args"] == {"anything": 1}
    warnings = [
        record
        for record in caplog.records
        if record.levelno == logging.WARNING and "unlisted_tool" in record.getMessage()
    ]
    assert len(warnings) == 1


def test_valid_call_uses_the_catalog_in_state_instead_of_reloading(monkeypatch):
    _routing(monkeypatch, selected_model_id="m1")
    monkeypatch.setattr(mw, "active_model_is_image", lambda model_id=None: False)
    monkeypatch.setattr(mw, "build_runtime_model_catalog", _no_catalog_reload)
    catalog = [
        {"model_id": "m1", "name": "Iris", "modality": "tabular", "model_type": "classifier"}
    ]
    call = _tc("get_prediction", {"instance": IRIS_INSTANCE})

    result = XAIToolGuard().wrap_tool_call(
        _request(
            call,
            [HumanMessage(content="Predict."), AIMessage(content="", tool_calls=[call])],
            model_catalog=catalog,
        ),
        _Handler(),
    )

    assert _payload(result)["model_used"]["name"] == "Iris"


def test_empty_catalog_in_state_is_used_without_reloading(monkeypatch):
    _routing(monkeypatch, selected_model_id="m1")
    monkeypatch.setattr(mw, "active_model_is_image", lambda model_id=None: False)
    monkeypatch.setattr(mw, "build_runtime_model_catalog", _no_catalog_reload)
    call = _tc("get_prediction", {"instance": IRIS_INSTANCE})

    result = XAIToolGuard().wrap_tool_call(
        _request(
            call,
            [HumanMessage(content="Predict."), AIMessage(content="", tool_calls=[call])],
            model_catalog=[],
        ),
        _Handler(),
    )

    assert "model_used" not in _payload(result)


async def test_async_guard_uses_the_catalog_in_state(monkeypatch):
    _routing(monkeypatch, selected_model_id="m1")
    monkeypatch.setattr(mw, "active_model_is_image", lambda model_id=None: False)
    monkeypatch.setattr(mw, "build_runtime_model_catalog", _no_catalog_reload)
    catalog = [
        {"model_id": "m1", "name": "Iris", "modality": "tabular", "model_type": "classifier"}
    ]
    call = _tc("get_prediction", {"instance": IRIS_INSTANCE})
    handler = _Handler()

    async def async_handler(request: ToolCallRequest) -> ToolMessage:
        return handler(request)

    result = await XAIToolGuard().awrap_tool_call(
        _request(
            call,
            [HumanMessage(content="Predict."), AIMessage(content="", tool_calls=[call])],
            model_catalog=catalog,
        ),
        async_handler,
    )

    assert _payload(result)["model_used"]["model_id"] == "m1"


def _no_catalog_reload(_ids=None):
    raise AssertionError("the catalog should come from the run state, not from disk")


def test_resolved_model_id_overrides_the_model_supplied_one(monkeypatch):
    """The routed model_id always wins over a model_id the LLM put in the args."""
    _routing(monkeypatch, selected_model_id="m1")
    monkeypatch.setattr(mw, "active_model_is_image", lambda model_id=None: False)
    monkeypatch.setattr(
        mw,
        "build_runtime_model_catalog",
        lambda _ids=None: [
            {"model_id": "m1", "name": "Iris", "modality": "tabular", "model_type": "classifier"}
        ],
    )
    call = _tc("get_prediction", {"model_id": "hallucinated", "instance": IRIS_INSTANCE})
    handler = _Handler()

    XAIToolGuard().wrap_tool_call(
        _request(
            call, [HumanMessage(content="Predict."), AIMessage(content="", tool_calls=[call])]
        ),
        handler,
    )

    assert handler.calls[0]["args"]["model_id"] == "m1"


def test_unknown_model_id_with_a_single_model_is_not_executed(monkeypatch):
    """With one registered model, a hallucinated model_id is refused, not replaced."""
    for module in (model_routing, mw):
        monkeypatch.setattr(
            module,
            "build_runtime_model_catalog",
            lambda _ids=None: [{"model_id": "m1", "name": "Iris", "modality": "tabular"}],
        )
    monkeypatch.setattr(model_routing.loader, "get_active", lambda: None)
    monkeypatch.setattr(mw, "active_model_is_image", lambda model_id=None: False)
    call = _tc("get_prediction", {"model_id": "m1-corrupted", "instance": IRIS_INSTANCE})
    handler = _Handler()

    result = XAIToolGuard().wrap_tool_call(
        _request(
            call, [HumanMessage(content="Predict."), AIMessage(content="", tool_calls=[call])]
        ),
        handler,
    )

    assert handler.calls == []
    payload = _payload(result)
    assert payload["status"] == "not_executed"
    assert payload["reason"] == "Unknown model ID: m1-corrupted."


class _RaisingHandler:
    """A tool executor whose tool fails with the given exception."""

    def __init__(self, error: BaseException):
        self.error = error

    def __call__(self, request: ToolCallRequest) -> ToolMessage:
        raise self.error


def test_tool_exception_becomes_an_error_tool_message(monkeypatch, caplog):
    _routing(monkeypatch)
    monkeypatch.setattr(mw, "active_model_is_image", lambda model_id=None: False)
    call = _tc("get_prediction", {"instance": IRIS_INSTANCE}, "c-err")

    with caplog.at_level(logging.ERROR, logger=mw.__name__):
        result = XAIToolGuard().wrap_tool_call(
            _request(
                call,
                [HumanMessage(content="Predict."), AIMessage(content="", tool_calls=[call])],
            ),
            _RaisingHandler(ValueError("model file is missing")),
        )

    assert isinstance(result, ToolMessage)
    assert result.tool_call_id == "c-err"
    assert result.name == "get_prediction"
    assert _payload(result) == {"error": "get_prediction failed: ValueError: model file is missing"}
    assert any(record.exc_info for record in caplog.records)


def test_tool_error_message_is_truncated_to_300_characters(monkeypatch):
    _routing(monkeypatch)
    monkeypatch.setattr(mw, "active_model_is_image", lambda model_id=None: False)
    call = _tc("get_prediction", {"instance": IRIS_INSTANCE})

    result = XAIToolGuard().wrap_tool_call(
        _request(
            call, [HumanMessage(content="Predict."), AIMessage(content="", tool_calls=[call])]
        ),
        _RaisingHandler(RuntimeError("x" * 1000)),
    )

    error = _payload(result)["error"]
    assert error == "get_prediction failed: RuntimeError: " + "x" * 300


def test_graph_interrupt_from_a_tool_still_propagates(monkeypatch):
    _routing(monkeypatch)
    monkeypatch.setattr(mw, "active_model_is_image", lambda model_id=None: False)
    call = _tc("get_prediction", {"instance": IRIS_INSTANCE})

    with pytest.raises(GraphInterrupt):
        XAIToolGuard().wrap_tool_call(
            _request(
                call,
                [HumanMessage(content="Predict."), AIMessage(content="", tool_calls=[call])],
            ),
            _RaisingHandler(GraphInterrupt()),
        )


async def test_async_tool_exception_becomes_an_error_tool_message(monkeypatch):
    _routing(monkeypatch)
    monkeypatch.setattr(mw, "active_model_is_image", lambda model_id=None: False)
    call = _tc("get_prediction", {"instance": IRIS_INSTANCE}, "c-async")

    async def failing_handler(request: ToolCallRequest) -> ToolMessage:
        raise OSError("disk went away")

    result = await XAIToolGuard().awrap_tool_call(
        _request(
            call,
            [HumanMessage(content="Predict."), AIMessage(content="", tool_calls=[call])],
        ),
        failing_handler,
    )

    assert result.tool_call_id == "c-async"
    assert _payload(result) == {"error": "get_prediction failed: OSError: disk went away"}


async def test_async_graph_interrupt_from_a_tool_still_propagates(monkeypatch):
    _routing(monkeypatch)
    monkeypatch.setattr(mw, "active_model_is_image", lambda model_id=None: False)
    call = _tc("get_prediction", {"instance": IRIS_INSTANCE})

    async def interrupting_handler(request: ToolCallRequest) -> ToolMessage:
        raise GraphInterrupt()

    with pytest.raises(GraphInterrupt):
        await XAIToolGuard().awrap_tool_call(
            _request(
                call,
                [HumanMessage(content="Predict."), AIMessage(content="", tool_calls=[call])],
            ),
            interrupting_handler,
        )


def test_bash_passes_the_guard_untouched_even_when_all_models_are_off(monkeypatch):
    # Coding does not depend on the model catalog: no routing, no image, no FunctionSpec.
    _routing(monkeypatch, routing_ok=False, routing_reason="All models are turned off")
    handler = _Handler()
    call = _tc("bash", {"command": "ls"})

    result = XAIToolGuard().wrap_tool_call(
        _request(call, [HumanMessage(content="run ls")]), handler
    )

    assert handler.calls == [call]
    assert _payload(result) == {"ok": True, "args": {"command": "ls"}}
