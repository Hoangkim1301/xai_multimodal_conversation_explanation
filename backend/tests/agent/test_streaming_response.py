import json
from functools import partial

import httpx
import pytest
from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, MessagesState, StateGraph

from src.agent import nodes


def test_openai_text_stream_matches_saved_answer(monkeypatch):
    def respond(request):
        assert json.loads(request.content)["stream"] is True
        events = []
        deltas = [
            {"reasoning": "Plan"},
            {"content": "Hello"},
            {"content": " world"},
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": "get_model_information", "arguments": '{"model_id":'},
                    }
                ]
            },
            {"tool_calls": [{"index": 0, "function": {"arguments": '"iris"}'}}]},
        ]
        for delta in deltas:
            chunk = {
                "id": "test-completion",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "test",
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
            events.append("data: " + json.dumps(chunk) + "\n\n")
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            text="".join(events) + "data: [DONE]\n\n",
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(nodes.settings, "llm_api_key", "test")
        monkeypatch.setattr(nodes.settings, "llm_base_url", "http://test/v1")
        monkeypatch.setattr(
            nodes, "_StreamingChatOpenAI", partial(nodes._StreamingChatOpenAI, http_client=client)
        )
        graph = StateGraph(MessagesState)
        graph.add_node(
            "reply",
            lambda state: {"messages": [nodes._invoke_openai_compatible(state["messages"])]},
        )
        graph.add_edge(START, "reply")
        graph.add_edge("reply", END)
        events = list(
            graph.compile().stream(
                {"messages": [HumanMessage(content="Hi")]}, stream_mode=["messages", "updates"]
            )
        )
    chunks = [data[0] for mode, data in events if mode == "messages" and data[0].content]
    assert [chunk.content for chunk in chunks] == ["Hello", " world"]
    final = events[-1][1]["reply"]["messages"][0]
    assert final.content == "Hello world"
    assert final.additional_kwargs["reasoning"] == "Plan"
    assert final.tool_calls == [
        {
            "type": "tool_call",
            "name": "get_model_information",
            "args": {"model_id": "iris"},
            "id": "call-1",
        }
    ]
    assert all(chunk.id == final.id for chunk in chunks)


@pytest.mark.parametrize(
    ("model", "requested", "expected"),
    [
        ("Qwen/Qwen3.8-27B", False, False),
        ("Qwen/Qwen3.8-27B", True, True),
        ("Qwen/Qwen3.8-27B", None, None),
        ("other-model", False, None),
    ],
)
def test_turn_thinking_setting_reaches_chat_request(monkeypatch, model, requested, expected):
    payloads = []

    def respond(request):
        payloads.append(json.loads(request.content))
        chunk = {
            "id": "reply",
            "model": model,
            "choices": [{"index": 0, "delta": {"content": "Hello"}, "finish_reason": "stop"}],
        }
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            text="data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n",
        )

    monkeypatch.setattr(nodes.settings, "agent_model", model)
    monkeypatch.setattr(nodes.settings, "llm_provider", "openai-compatible")
    monkeypatch.setattr(nodes.settings, "llm_api_key", "test")
    monkeypatch.setattr(nodes.settings, "llm_base_url", "http://test/v1")
    monkeypatch.setattr(nodes, "build_runtime_model_catalog", lambda: [])
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(
            nodes, "_StreamingChatOpenAI", partial(nodes._StreamingChatOpenAI, http_client=client)
        )
        config = {"configurable": {} if requested is None else {"xai_enable_thinking": requested}}
        nodes.call_model({"messages": [HumanMessage(content="Hi")]}, config, lambda _: None)
    assert len(payloads) == 1
    assert payloads[0]["stream"] and payloads[0]["tools"]
    if expected is None:
        assert "chat_template_kwargs" not in payloads[0]
    else:
        assert payloads[0]["chat_template_kwargs"] == {"enable_thinking": expected}
