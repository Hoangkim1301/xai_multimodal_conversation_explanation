"""Integration tests for the outer graph (prepare -> agent) with a scripted chat model.

The chat model is scripted so the tests run without a live LLM. The create_agent
loop, the middleware, and the XAI tools are real: the prediction runs against a
registered Iris model.
"""

import json
import pickle
from types import SimpleNamespace

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from src.agent import middleware
from src.agent.graph import graph
from src.models import instance_store, loader
from src.models import metadata as meta_module
from src.models.instance_store import InstanceRecord
from src.models.metadata import DatasetMetadata, FeatureSpec, ModelMetadata

IRIS_INSTANCE = {
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2,
}


class ScriptedChatModel(BaseChatModel):
    """Replies with scripted turns in order; repeats the last turn when the script runs out."""

    script: list[dict]
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs):
        turn = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        message = AIMessage(content=turn["content"], tool_calls=turn["tool_calls"])
        return ChatResult(generations=[ChatGeneration(message=message)])


def _say(text: str) -> dict:
    return {"content": text, "tool_calls": []}


def _call(name: str, args: dict, call_id: str) -> dict:
    return {
        "content": "",
        "tool_calls": [{"id": call_id, "name": name, "args": args, "type": "tool_call"}],
    }


def _use_script(monkeypatch, script: list[dict]) -> ScriptedChatModel:
    model = ScriptedChatModel(script=script)
    monkeypatch.setattr(middleware, "create_llm", lambda **kwargs: model)
    return model


@pytest.fixture(autouse=True)
def reset_state():
    loader.clear_registry()
    meta_module.clear()
    yield
    loader.clear_registry()
    meta_module.clear()


@pytest.fixture
def iris_record(tmp_path):
    """Register a real DecisionTree on Iris so get_prediction has a live model."""
    X, y = load_iris(return_X_y=True)
    clf = DecisionTreeClassifier(max_depth=2).fit(X, y)
    path = tmp_path / "iris.pkl"
    path.write_bytes(pickle.dumps(clf))
    record = loader.load_model(path)
    loader.register(record)
    meta = ModelMetadata(
        name="Iris classifier",
        dataset=DatasetMetadata(
            name="Iris",
            feature_specs=[
                FeatureSpec(name="sepal_length", dtype="float"),
                FeatureSpec(name="sepal_width", dtype="float"),
                FeatureSpec(name="petal_length", dtype="float"),
                FeatureSpec(name="petal_width", dtype="float"),
            ],
            target_classes=["setosa", "versicolor", "virginica"],
        ),
    )
    meta_module.store(record.model_id, meta)
    return record


def _tool_messages(messages: list[BaseMessage]) -> list[ToolMessage]:
    return [m for m in messages if isinstance(m, ToolMessage)]


def test_plain_answer_needs_no_tool(monkeypatch):
    _use_script(monkeypatch, [_say("I can explain model predictions.")])

    result = graph.invoke({"messages": [HumanMessage(content="What can you do?")]})

    assert result["messages"][-1].content == "I can explain model predictions."
    assert _tool_messages(result["messages"]) == []


def test_model_calls_xai_tool_and_answers(iris_record, monkeypatch):
    _use_script(
        monkeypatch,
        [
            _call("get_prediction", {"instance": IRIS_INSTANCE}, "call_1"),
            _say("The model predicts setosa."),
        ],
    )

    result = graph.invoke({"messages": [HumanMessage(content="Predict this iris flower.")]})

    [tool_message] = _tool_messages(result["messages"])
    tool_result = json.loads(tool_message.content)
    assert tool_result["predicted_label"] in iris_record.classes
    assert tool_result["model_used"]["name"] == "Iris classifier"
    assert result["messages"][-1].content == "The model predicts setosa."


def test_model_fixes_a_rejected_call_in_the_same_turn(iris_record, monkeypatch):
    _use_script(
        monkeypatch,
        [
            _call("get_prediction", {}, "call_1"),
            _call("get_prediction", {"instance": IRIS_INSTANCE}, "call_2"),
            _say("Done."),
        ],
    )

    result = graph.invoke({"messages": [HumanMessage(content="Predict this iris flower.")]})

    rejected, executed = _tool_messages(result["messages"])
    assert rejected.tool_call_id == "call_1"
    rejection = json.loads(rejected.content)
    assert rejection["status"] == "not_executed"
    assert "instance" in rejection["missing_args"]
    assert executed.tool_call_id == "call_2"
    assert "predicted_label" in json.loads(executed.content)


def test_step_limit_ends_turn_with_plain_reply(iris_record, monkeypatch):
    monkeypatch.setattr(middleware, "MAX_MODEL_CALLS", 3)
    _use_script(monkeypatch, [_call("get_prediction", {}, "call_loop")])

    result = graph.invoke({"messages": [HumanMessage(content="Predict.")]})

    assert result["messages"][-1].content.startswith("I could not finish that request")


def test_stream_reports_step_events(iris_record, monkeypatch):
    _use_script(
        monkeypatch,
        [
            _call("get_prediction", {"instance": IRIS_INSTANCE}, "call_1"),
            _say("Done."),
        ],
    )

    events = [
        chunk
        for _ns, chunk in graph.stream(
            {"messages": [HumanMessage(content="Predict.")]},
            stream_mode="custom",
            subgraphs=True,
        )
        if isinstance(chunk, dict) and chunk.get("ns") == "step"
    ]

    steps = [event["data"]["step"] for event in events]
    assert steps[0] == "analyzing"
    assert "tool_selected" in steps
    assert "running_tool" in steps


def test_stream_carries_reasoning_blocks_for_model_node(monkeypatch):
    # The scripted model does not stream tokens; LangGraph emits its full message once,
    # and that messages event must still carry the thinking block for the agent node.
    _use_script(
        monkeypatch,
        [
            {
                "content": [
                    {"type": "thinking", "thinking": "Plan.", "index": 0},
                    {"type": "text", "text": "Answer.", "index": 1},
                ],
                "tool_calls": [],
            }
        ],
    )

    agent_messages = [
        message
        for _ns, (message, meta) in graph.stream(
            {"messages": [HumanMessage(content="Hello.")]},
            stream_mode="messages",
            subgraphs=True,
        )
        if meta.get("langgraph_node") == "model"
    ]

    assert any(
        isinstance(message.content, list)
        and any(
            item.get("type") == "thinking" and item.get("thinking") == "Plan."
            for item in message.content
            if isinstance(item, dict)
        )
        for message in agent_messages
    )


def test_default_cap_ends_a_long_tool_loop_with_the_reply(iris_record, monkeypatch):
    # Every call is refused (missing args), so the model keeps asking for tools until the cap.
    _use_script(monkeypatch, [_call("get_prediction", {}, "call_loop")])

    result = graph.invoke({"messages": [HumanMessage(content="Predict.")]})

    assert result["messages"][-1].content.startswith("I could not finish that request")


async def test_agent_runs_asynchronously_like_the_langgraph_server(iris_record, monkeypatch):
    # The server runs the graph with astream/ainvoke; the async middleware hooks must exist.
    _use_script(
        monkeypatch,
        [
            _call("get_prediction", {"instance": IRIS_INSTANCE}, "call_1"),
            _say("Done."),
        ],
    )

    result = await graph.ainvoke({"messages": [HumanMessage(content="Predict.")]})

    assert _tool_messages(result["messages"])[0].tool_call_id == "call_1"
    assert result["messages"][-1].content == "Done."


class _RecordingChatModel(ScriptedChatModel):
    """Scripted model that keeps the messages it was shown."""

    seen: list = []

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(list(messages))
        return super()._generate(messages, stop, run_manager, **kwargs)


class _ImagePath:
    def read_bytes(self) -> bytes:
        return b"image-bytes"

    def stat(self):
        return SimpleNamespace(st_mtime_ns=1, st_size=len(b"image-bytes"))


def _attach_image_to(monkeypatch, thread_id: str) -> list[str]:
    """Register an image for one thread only; return the thread ids looked up."""
    lookups: list[str] = []
    record = InstanceRecord(
        instance_id="image-1",
        instance_type="image",
        path=_ImagePath(),
        original_name="digit.png",
        mime_type="image/png",
        thread_id=thread_id,
    )

    def get_for_thread(requested):
        lookups.append(requested)
        return record if requested == thread_id else None

    monkeypatch.setattr(instance_store, "get_for_thread", get_for_thread)
    monkeypatch.setattr(instance_store, "get", lambda instance_id: record)
    return lookups


def _record_model(monkeypatch) -> _RecordingChatModel:
    model = _RecordingChatModel(script=[_say("Seen.")], seen=[])
    monkeypatch.setattr(middleware, "create_llm", lambda **kwargs: model)
    return model


def _last_human_content(model: _RecordingChatModel):
    return [m for m in model.seen[-1] if isinstance(m, HumanMessage)][-1].content


def test_run_context_reaches_the_nested_agent(monkeypatch):
    # The server passes `context` as a plain dict; the outer graph turns it into
    # XAIContext and the create_agent subgraph node inherits it.
    lookups = _attach_image_to(monkeypatch, "thread-1")
    model = _record_model(monkeypatch)

    result = graph.invoke(
        {"messages": [HumanMessage(content="Look.")]},
        context={"thread_id": "thread-1"},
    )

    assert result["active_image_id"] == "image-1"
    assert lookups[0] == "thread-1"
    assert set(lookups) == {"thread-1"}
    content = _last_human_content(model)
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")


async def test_run_context_reaches_the_async_nested_agent(monkeypatch):
    _attach_image_to(monkeypatch, "thread-1")
    model = _record_model(monkeypatch)

    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="Look.")]},
        context={"thread_id": "thread-1"},
    )

    assert result["active_image_id"] == "image-1"
    assert _last_human_content(model)[1]["type"] == "image_url"


def test_no_context_means_no_thread_image(monkeypatch):
    _attach_image_to(monkeypatch, "thread-1")
    model = _record_model(monkeypatch)

    result = graph.invoke({"messages": [HumanMessage(content="Look.")]})

    assert result["active_image_id"] is None
    assert _last_human_content(model) == "Look."


def test_another_threads_image_is_not_attached(monkeypatch):
    _attach_image_to(monkeypatch, "thread-1")
    model = _record_model(monkeypatch)

    result = graph.invoke(
        {"messages": [HumanMessage(content="Look.")]},
        context={"thread_id": "thread-2"},
    )

    assert result["active_image_id"] is None
    assert _last_human_content(model) == "Look."


def test_old_configurable_key_is_no_longer_read(monkeypatch):
    _attach_image_to(monkeypatch, "thread-1")
    _record_model(monkeypatch)

    result = graph.invoke(
        {"messages": [HumanMessage(content="Look.")]},
        config={"configurable": {"xai_thread_id": "thread-1"}},
    )

    assert result["active_image_id"] is None


def test_graph_declares_the_context_schema_the_server_filters_by():
    # langgraph-api drops context keys that are not in the graph's context JSON schema.
    assert "thread_id" in graph.get_context_jsonschema()["properties"]
