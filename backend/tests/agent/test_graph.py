"""Integration tests for the LangGraph agent graph tool-calling route.

These tests verify that:
  - The graph correctly routes through ToolNode when the model emits a tool call.
  - The get_prediction tool is actually executed against the active model.
  - The tool result (ToolMessage) is returned in the final state.
  - The clarification loop routes to clarify when args are missing.

A deterministic mock is used for the LLM node so the tests run without a live
Ollama/OpenAI endpoint.
"""

import json
import pickle

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from src.agent.model_routing import RoutingCandidate, RoutingDecision, build_runtime_model_catalog
from src.agent.nodes import clarify_missing_args, route_model_selection, validate_tool_args
from src.agent.state import AgentState
from src.agent.tools.registry import TOOLS
from src.models import loader
from src.models import metadata as meta_module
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


def _build_simple_test_graph(mock_call_model):
    """Build a simple graph without validate/clarify for basic tool-call tests."""
    builder = StateGraph(AgentState)
    builder.add_node("agent", mock_call_model)
    builder.add_node("tools", ToolNode(TOOLS))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_edge("tools", "agent")
    return builder.compile()


def _build_full_test_graph(mock_call_model):
    """Build an isolated test graph that mirrors the full production topology:
    START → agent → (route_from_agent) → validate → (tools | clarify) → ...
    """
    builder = StateGraph(AgentState)
    builder.add_node("agent", mock_call_model)
    builder.add_node("route_model", route_model_selection)
    builder.add_node("validate", validate_tool_args)
    builder.add_node("clarify", clarify_missing_args)
    builder.add_node("tools", ToolNode(TOOLS))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", _route_from_agent)
    builder.add_conditional_edges("route_model", _route_from_route_model)
    builder.add_conditional_edges("validate", _route_from_validate)
    builder.add_edge("clarify", END)
    builder.add_edge("tools", "agent")
    return builder.compile()


def _route_from_agent(state: AgentState) -> str:
    target = tools_condition(state)
    if target == END:
        return END
    return "route_model"


def _route_from_route_model(state: AgentState) -> str:
    if state.get("routing_ok", True):
        return "validate"
    return "clarify"


def _route_from_validate(state: AgentState) -> str:
    if state.get("validation_ok", True):
        return "tools"
    return "clarify"


# ---------------------------------------------------------------------------
# Tests — simple tool-calling route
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

    graph = _build_simple_test_graph(mock_call_model)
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

    graph = _build_simple_test_graph(mock_call_model)
    result = graph.invoke({"messages": [HumanMessage(content="Predict for this instance.")]})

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

    graph = _build_simple_test_graph(mock_call_model)
    result = graph.invoke({"messages": [HumanMessage(content="Predict something.")]})

    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 1

    tool_result = json.loads(tool_messages[0].content)
    assert "error" in tool_result
    assert "upload" in tool_result["error"].lower()


# ---------------------------------------------------------------------------
# Tests — clarification loop
# ---------------------------------------------------------------------------


def test_graph_routes_to_clarify_when_instance_missing():
    """When the model emits a tool call missing the 'instance' arg, the
    validate node should set validation_ok=False and route to clarify."""
    tool_call_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "call_clarify_001",
                "name": "get_local_explanation",
                "args": {},
                "type": "tool_call",
            }
        ],
    )

    def mock_call_model(state: AgentState) -> dict:
        return {"messages": [tool_call_msg]}

    def mock_clarify(state: AgentState) -> dict:
        return {"messages": [AIMessage(content="I need more details.")]}

    builder = StateGraph(AgentState)
    builder.add_node("agent", mock_call_model)
    builder.add_node("route_model", route_model_selection)
    builder.add_node("validate", validate_tool_args)
    builder.add_node("clarify", mock_clarify)
    builder.add_node("tools", ToolNode(TOOLS))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", _route_from_agent)
    builder.add_conditional_edges("route_model", _route_from_route_model)
    builder.add_conditional_edges("validate", _route_from_validate)
    builder.add_edge("clarify", END)
    builder.add_edge("tools", "agent")
    graph = builder.compile()

    result = graph.invoke({"messages": [HumanMessage(content="Why did it predict that?")]})

    assert result.get("validation_ok") is False
    assert result.get("missing_args_info") is not None
    last_msg = result["messages"][-1]
    assert isinstance(last_msg, AIMessage)


def test_graph_routes_to_tools_when_args_valid(iris_record):
    """When the model emits a tool call with a full instance, validate should
    set validation_ok=True and route to the tools node."""
    tool_call_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "call_valid_001",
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
    summary_msg = AIMessage(content="Done.")

    call_count = {"n": 0}

    def mock_call_model(state: AgentState) -> dict:
        if call_count["n"] == 0:
            call_count["n"] += 1
            return {"messages": [tool_call_msg]}
        return {"messages": [summary_msg]}

    graph = _build_full_test_graph(mock_call_model)
    result = graph.invoke({"messages": [HumanMessage(content="Predict for sepal_length=5.1")]})

    assert result.get("validation_ok") is True
    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_messages) >= 1


# ---------------------------------------------------------------------------
# Tests — run_tools wrapper (step event emission wrapper)
# ---------------------------------------------------------------------------


def test_run_tools_executes_tools(iris_record):
    """run_tools wrapper should execute tools when included in a graph.

    Uses graph.invoke() — same pattern as existing tests in this file.
    """
    from src.agent.tools.runner import run_tools

    tool_call_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "call_step_001",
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
    summary_msg = AIMessage(content="Done.")
    call_count = {"n": 0}

    def mock_call_model(state: AgentState) -> dict:
        if call_count["n"] == 0:
            call_count["n"] += 1
            return {"messages": [tool_call_msg]}
        return {"messages": [summary_msg]}

    builder = StateGraph(AgentState)
    builder.add_node("agent", mock_call_model)
    builder.add_node("route_model", route_model_selection)
    builder.add_node("validate", validate_tool_args)
    builder.add_node("tools", run_tools)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", _route_from_agent)
    builder.add_conditional_edges("route_model", _route_from_route_model)
    builder.add_conditional_edges("validate", _route_from_validate)
    builder.add_edge("tools", "agent")
    graph = builder.compile()

    result = graph.invoke({"messages": [HumanMessage(content="Predict.")]})

    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_messages) >= 1
    assert tool_messages[0].name == "get_prediction"
    tool_result = json.loads(tool_messages[0].content)
    assert tool_result["model_used"] == {
        "name": "Iris classifier",
        "modality": "tabular",
        "model_type": "classifier",
    }


def test_model_catalog_is_injected_into_state(iris_record):
    catalog = build_runtime_model_catalog()
    assert len(catalog) == 1
    entry = catalog[0]
    assert entry["name"] == "Iris classifier"
    assert entry["feature_summary"]


@pytest.mark.skip(reason="Replaced by deterministic main-model selection tests.")
def test_route_model_selection_switches_to_text_model(tmp_path, monkeypatch):
    tabular_record = _register_model(
        tmp_path,
        "iris.pkl",
        "Tabular Iris",
        DatasetMetadata(
            name="Iris",
            feature_specs=[
                FeatureSpec(name="sepal_length", dtype="float"),
            ],
            target_classes=["setosa", "versicolor", "virginica"],
        ),
    )
    text_record = _register_model(
        tmp_path,
        "sentiment.pkl",
        "Sentiment model",
        DatasetMetadata(
            name="Movie Reviews",
            target_classes=["negative", "positive"],
        ),
        extra_meta={"description": "Text sentiment classifier for reviews."},
    )
    tabular_record.modality = "tabular"
    text_record.modality = "text"
    loader.set_active(tabular_record.model_id)
    _mock_router_decision(
        monkeypatch,
        RoutingDecision(
            decision="select",
            selected_model_id=text_record.model_id,
            confidence="high",
            reason="The request is a text review classification request.",
            candidate_models=[
                RoutingCandidate(
                    model_id=text_record.model_id,
                    reason="Only the sentiment model matches the text review request.",
                )
            ],
        ),
    )

    result = route_model_selection(
        {
            "messages": [
                HumanMessage(content="Classify this text review."),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_route_001",
                            "name": "get_prediction",
                            "args": {"instance": {"text": "This movie was amazing."}},
                            "type": "tool_call",
                        }
                    ],
                ),
            ]
        },
        config={},
        writer=lambda event: None,
    )

    assert result["routing_ok"] is True
    assert result["selected_model_id"] == text_record.model_id
    assert loader.get_active().model_id == text_record.model_id


@pytest.mark.skip(reason="Replaced by deterministic main-model selection tests.")
def test_route_model_selection_requests_clarification_for_ambiguous_models(tmp_path, monkeypatch):
    first = _register_model(
        tmp_path,
        "credit_a.pkl",
        "Credit Risk A",
        DatasetMetadata(
            name="German Credit",
            feature_specs=[FeatureSpec(name="age", dtype="float")],
            target_classes=["bad", "good"],
        ),
        extra_meta={"description": "Credit risk classifier for loan applications."},
    )
    second = _register_model(
        tmp_path,
        "credit_b.pkl",
        "Credit Risk B",
        DatasetMetadata(
            name="German Credit",
            feature_specs=[FeatureSpec(name="age", dtype="float")],
            target_classes=["bad", "good"],
        ),
        extra_meta={"description": "Alternative credit risk classifier for loan applications."},
    )
    first.modality = "tabular"
    second.modality = "tabular"
    _mock_router_decision(
        monkeypatch,
        RoutingDecision(
            decision="clarify",
            confidence="medium",
            reason="Both credit risk models look equally relevant.",
            candidate_models=[
                RoutingCandidate(
                    model_id=first.model_id, reason="Matches credit-risk performance intent."
                ),
                RoutingCandidate(
                    model_id=second.model_id, reason="Also matches credit-risk performance intent."
                ),
            ],
        ),
    )

    result = route_model_selection(
        {
            "messages": [
                HumanMessage(content="Explain the credit model performance."),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_route_002",
                            "name": "get_model_performance",
                            "args": {"metric": "accuracy"},
                            "type": "tool_call",
                        }
                    ],
                ),
            ]
        },
        config={},
        writer=lambda event: None,
    )

    assert result["routing_ok"] is False
    assert len(result["routing_candidates"]) >= 2


def _register_model(tmp_path, filename, name, dataset, extra_meta=None):
    X, y = load_iris(return_X_y=True)
    clf = DecisionTreeClassifier(max_depth=2).fit(X, y)
    path = tmp_path / filename
    path.write_bytes(pickle.dumps(clf))
    record = loader.load_model(path)
    loader.register(record)
    extra_meta = extra_meta or {}
    meta_module.store(
        record.model_id,
        ModelMetadata(
            name=name,
            algorithm=extra_meta.get("algorithm", "DecisionTree"),
            description=extra_meta.get("description", ""),
            training_notes=extra_meta.get("training_notes", ""),
            dataset=dataset,
        ),
    )
    return record


def _mock_router_decision(monkeypatch, decision):
    class FakeStructuredLLM:
        def with_config(self, config):
            assert config == {"tags": ["nostream"]}
            return self

        def invoke(self, messages):
            return decision

    class FakeBaseLLM:
        def with_config(self, config):
            assert config == {"tags": ["nostream"]}
            return self

        def with_structured_output(self, schema, **kwargs):
            assert kwargs == {"method": "function_calling"}
            return FakeStructuredLLM()

    monkeypatch.setattr(
        "src.agent.model_routing.create_llm",
        lambda **kwargs: FakeBaseLLM(),
    )


@pytest.mark.skip(reason="Replaced by deterministic main-model selection tests.")
def test_router_disables_streaming_for_structured_output(monkeypatch):
    captured = {}

    class FakeStructuredLLM:
        def with_config(self, config):
            return self

        def invoke(self, messages):
            return RoutingDecision(decision="stay", confidence="high")

    class FakeBaseLLM:
        def with_structured_output(self, schema, **kwargs):
            captured["structured_output_kwargs"] = kwargs
            return FakeStructuredLLM()

    def fake_create_llm(**kwargs):
        captured["create_llm_kwargs"] = kwargs
        return FakeBaseLLM()

    monkeypatch.setattr("src.agent.model_routing.create_llm", fake_create_llm)

    from src.agent.model_routing import _invoke_router_llm

    _invoke_router_llm([], [], [], None)

    assert captured["create_llm_kwargs"] == {"disable_streaming": True}
    assert captured["structured_output_kwargs"] == {"method": "function_calling"}


def test_graph_can_loop_through_prediction_then_llm_opinion(iris_record, monkeypatch):
    """The existing graph can sequence get_prediction followed by get_llm_opinion."""
    import json

    prediction_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "call_seq_001",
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
    opinion_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "call_seq_002",
                "name": "get_llm_opinion",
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
    final_msg = AIMessage(content="Model prediction and LLM opinion are both setosa.")

    call_count = {"n": 0}

    def mock_call_model(state: AgentState) -> dict:
        if call_count["n"] == 0:
            call_count["n"] += 1
            return {"messages": [prediction_msg]}
        if call_count["n"] == 1:
            call_count["n"] += 1
            return {"messages": [opinion_msg]}
        return {"messages": [final_msg]}

    monkeypatch.setattr(
        "src.agent.tools.llm_opinion.tool.create_llm",
        lambda: type(
            "FakeLLM",
            (),
            {
                "invoke": lambda self, messages: type(
                    "FakeResponse",
                    (),
                    {
                        "content": json.dumps(
                            {
                                "opinion_label": "0",
                                "confidence_level": "high",
                                "rationale": "The pattern looks like the first class.",
                                "alternatives": ["1"],
                            }
                        )
                    },
                )(),
            },
        )(),
    )

    graph = _build_simple_test_graph(mock_call_model)
    result = graph.invoke(
        {"messages": [HumanMessage(content="Give me the model prediction and a second opinion.")]}
    )

    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 2
    assert [m.name for m in tool_messages] == ["get_prediction", "get_llm_opinion"]
