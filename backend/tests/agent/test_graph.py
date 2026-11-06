"""Integration tests for the outer graph (prepare -> agent) with a scripted chat model.

The chat model is scripted so the tests run without a live LLM. The create_agent
loop, the middleware, and the XAI tools are real: the prediction runs against a
registered Iris model.
"""

import json
import pickle

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from src.agent import middleware
from src.agent.graph import graph
from src.models import loader
from src.models import metadata as meta_module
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
