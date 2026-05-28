"""Integration tests for the LangGraph agent graph tool-calling route.

These tests verify that:
  - The graph correctly routes through ToolNode when the model emits a tool call.
  - The get_prediction tool is actually executed against the active model.
  - The tool result (ToolMessage) is returned in the final state.

A deterministic mock is used for the LLM node so the tests run without a live
Ollama/OpenAI endpoint.
"""
import pickle

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

from src.agent.state import AgentState
from src.agent.tools.registry import TOOLS
from src.models import loader, metadata as meta_module
from src.models.metadata import DatasetMetadata, FeatureSpec, ModelMetadata


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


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


def _build_test_graph(mock_call_model):
    """Build an isolated test graph using the supplied mock model node.

    This mirrors the production graph topology exactly:
      START → agent → (tools_condition) → tools → agent → END
    """
    builder = StateGraph(AgentState)
    builder.add_node("agent", mock_call_model)
    builder.add_node("tools", ToolNode(TOOLS))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_edge("tools", "agent")
    return builder.compile()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_graph_routes_to_tool_and_returns_tool_message(iris_record):
    """When the model emits a get_prediction tool call, the graph executes the
    tool against the active Iris model and surfaces a ToolMessage in state."""
    tool_call_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "call_test_001",
                "name": "get_prediction",
                "args": {
                    "instance": {
                        "sepal_length": 5.1,
                        "sepal_width": 3.5,
                        "petal_length": 1.4,
                        "petal_width": 0.2,
                    }
                },
                "type": "tool_call",
            }
        ],
    )
    summary_msg = AIMessage(content="The model predicts setosa with high confidence.")

    call_count = {"n": 0}

    def mock_call_model(state: AgentState) -> dict:
        if call_count["n"] == 0:
            call_count["n"] += 1
            return {"messages": [tool_call_msg]}
        return {"messages": [summary_msg]}

    graph = _build_test_graph(mock_call_model)
    result = graph.invoke(
        {"messages": [HumanMessage(content="What does the model predict for sepal_length=5.1?")]}
    )

    messages = result["messages"]
    tool_messages = [m for m in messages if isinstance(m, ToolMessage)]

    assert len(tool_messages) == 1, "Expected exactly one ToolMessage in the graph output"
    assert tool_messages[0].name == "get_prediction"


def test_tool_result_contains_predicted_label(iris_record):
    """The ToolMessage content includes a predicted_label from the real model."""
    import json

    tool_call_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "call_test_002",
                "name": "get_prediction",
                "args": {
                    "instance": {
                        "sepal_length": 6.7,
                        "sepal_width": 3.0,
                        "petal_length": 5.2,
                        "petal_width": 2.3,
                    }
                },
                "type": "tool_call",
            }
        ],
    )
    summary_msg = AIMessage(content="Done.")

    call_count = {"n": 0}

    def mock_call_model(state: AgentState) -> dict:
        if call_count["n"] == 0:
            call_count["n"] += 1
            return {"messages": [tool_call_msg]}
        return {"messages": [summary_msg]}

    graph = _build_test_graph(mock_call_model)
    result = graph.invoke(
        {"messages": [HumanMessage(content="Predict for this instance.")]}
    )

    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 1

    tool_result = json.loads(tool_messages[0].content)
    assert "predicted_label" in tool_result
    assert tool_result["predicted_label"] in iris_record.classes
    assert tool_result["model_id"] == iris_record.model_id


def test_tool_returns_error_when_no_model_loaded():
    """When no model is active, get_prediction returns an error dict instead of crashing."""
    import json

    tool_call_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "call_test_003",
                "name": "get_prediction",
                "args": {"instance": {"x": 1.0}},
                "type": "tool_call",
            }
        ],
    )
    summary_msg = AIMessage(content="No model loaded.")

    call_count = {"n": 0}

    def mock_call_model(state: AgentState) -> dict:
        if call_count["n"] == 0:
            call_count["n"] += 1
            return {"messages": [tool_call_msg]}
        return {"messages": [summary_msg]}

    graph = _build_test_graph(mock_call_model)
    result = graph.invoke(
        {"messages": [HumanMessage(content="Predict something.")]}
    )

    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 1

    tool_result = json.loads(tool_messages[0].content)
    assert "error" in tool_result
    assert "upload" in tool_result["error"].lower()
