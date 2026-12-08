"""Opt-in live LLM proof of the SIMXAI agent with fixed XAI tool results.

From ``backend/`` run:
    $env:SIMXAI_RUN_AGENT_ONLY_LLM_POC = "1"
    ..\\.venv\\Scripts\\python.exe -m pytest tests/agent/test_agent_only_llm_poc.py -q

Configure ``LLM_PROVIDER``, ``LLM_BASE_URL``, and ``AGENT_MODEL`` as for the
agent service. ``LLM_API_KEY`` is also required for ``openai-compatible``.
The runner uses the configured endpoint and never registers or loads an XAI model.
"""

import json
import os

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from src.agent import middleware, model_routing, nodes
from src.agent.state import AgentState


@pytest.mark.skipif(
    os.getenv("SIMXAI_RUN_AGENT_ONLY_LLM_POC") != "1",
    reason="set SIMXAI_RUN_AGENT_ONLY_LLM_POC=1 to call the configured LLM",
)
def test_prediction_then_why_uses_context_and_fixture_results(monkeypatch):
    result = run_agent_only_scenario(monkeypatch)

    assert result["tool_names"] == ["get_prediction", "get_local_explanation"]
    assert result["prediction"] == {
        "predicted_label": "high risk",
        "confidence": 0.82,
        "all_probabilities": {"low risk": 0.18, "high risk": 0.82},
        "model_id": "fixture-heart-risk",
        "modality": "tabular",
        "model_used": {
            "name": "Heart risk classifier",
            "modality": "tabular",
            "model_type": "classifier",
        },
    }
    assert result["explanation"] == {
        "method": "shap",
        "predicted_label": "high risk",
        "top_positive": [{"feature": "bmi", "value": 31.2, "impact": 0.41}],
        "top_negative": [{"feature": "exercise_hours", "value": 2, "impact": -0.22}],
        "model_used": {
            "name": "Heart risk classifier",
            "modality": "tabular",
            "model_type": "classifier",
        },
    }
    assert "bmi" in result["follow_up_answer"].lower()
    assert result["calls"][1] == (
        "get_local_explanation",
        {"age": 47, "bmi": 31.2, "exercise_hours": 2},
        "high risk",
        "fixture-heart-risk",
    )


def run_agent_only_scenario(monkeypatch):
    """Run two production graph turns with real LLM decisions and fixed tool results."""
    catalog = [
        {
            "model_id": "fixture-heart-risk",
            "name": "Heart risk classifier",
            "modality": "tabular",
            "model_type": "classifier",
            "dataset_name": "Heart risk example",
            "classes": ["low risk", "high risk"],
            "feature_summary": "age, bmi, exercise_hours",
            "routing_hints": ["heart risk"],
        }
    ]
    prediction_result = {
        "predicted_label": "high risk",
        "confidence": 0.82,
        "all_probabilities": {"low risk": 0.18, "high risk": 0.82},
        "model_id": "fixture-heart-risk",
        "modality": "tabular",
    }
    explanation_result = {
        "method": "shap",
        "predicted_label": "high risk",
        "top_positive": [{"feature": "bmi", "value": 31.2, "impact": 0.41}],
        "top_negative": [{"feature": "exercise_hours", "value": 2, "impact": -0.22}],
    }
    calls = []

    @tool
    def get_prediction(instance: dict, model_id: str | None = None) -> dict:
        """Return the fixed prediction fixture for the supplied instance."""
        calls.append(("get_prediction", instance, model_id))
        return prediction_result

    @tool
    def get_local_explanation(
        instance: dict,
        prediction_label: str | None = None,
        model_id: str | None = None,
    ) -> dict:
        """Return the fixed local explanation fixture for the supplied instance."""
        calls.append(("get_local_explanation", instance, prediction_label, model_id))
        return explanation_result

    # Keep the production tool definitions/prompts for LLM selection, but point
    # the production graph's executor at test-only implementations with matching schemas.
    # The agent graph is built once at import, so build the same two-node graph here
    # with the test tools. Production code uses nodes.build_agent() with the real TOOLS.
    monkeypatch.setattr(nodes, "TOOLS", [get_prediction, get_local_explanation])
    monkeypatch.setattr(nodes, "build_runtime_model_catalog", lambda _ids=None: catalog)
    monkeypatch.setattr(model_routing, "build_runtime_model_catalog", lambda _ids=None: catalog)
    monkeypatch.setattr(middleware, "build_runtime_model_catalog", lambda _ids=None: catalog)
    builder = StateGraph(AgentState)
    builder.add_node("prepare", nodes.prepare_turn)
    builder.add_node("agent", nodes.build_agent())
    builder.add_edge(START, "prepare")
    builder.add_edge("prepare", "agent")
    builder.add_edge("agent", END)
    graph = builder.compile()

    first = graph.invoke(
        {
            "messages": [
                HumanMessage(
                    content=("Predict heart risk for age 47, bmi 31.2, and exercise_hours 2.")
                )
            ]
        }
    )
    first_messages = first["messages"]
    second = graph.invoke(
        {
            "messages": [
                *first_messages,
                HumanMessage(content="Why did it predict that?"),
            ]
        }
    )

    tool_messages = [message for message in second["messages"] if isinstance(message, ToolMessage)]
    assistant_messages = [
        message for message in second["messages"] if isinstance(message, AIMessage)
    ]
    prediction = next(
        json.loads(message.content) for message in tool_messages if message.name == "get_prediction"
    )
    explanation = next(
        json.loads(message.content)
        for message in tool_messages
        if message.name == "get_local_explanation"
    )
    return {
        "tool_names": [message.name for message in tool_messages],
        "prediction": prediction,
        "explanation": explanation,
        "follow_up_answer": str(assistant_messages[-1].content),
        "calls": calls,
    }
