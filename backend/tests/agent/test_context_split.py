from types import SimpleNamespace

from langchain.agents.middleware.types import ModelResponse
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.tools import tool
from src.agent.middleware import with_context_split


@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


def _request(system="x" * 400, tools=(add,)):
    return SimpleNamespace(
        system_message=SystemMessage(content=system) if system is not None else None,
        tools=list(tools),
    )


def test_the_reply_carries_a_system_and_tools_estimate():
    reply = AIMessage(content="hi")
    response = ModelResponse(result=[reply])

    assert with_context_split(response, _request()) is response

    split = reply.additional_kwargs["context_split"]
    assert split["system"] == 100  # 400 characters at four per token
    assert split["tools"] > 0


def test_a_bare_message_and_a_dict_tool_work_too():
    reply = AIMessage(content="hi")
    tool_dict = {"type": "function", "function": {"name": "t", "parameters": {}}}

    with_context_split(reply, _request(system=None, tools=[tool_dict]))

    assert reply.additional_kwargs["context_split"]["system"] == 0
    assert reply.additional_kwargs["context_split"]["tools"] > 0


def test_a_failed_estimate_leaves_the_reply_alone():
    reply = AIMessage(content="hi")
    broken = SimpleNamespace(system_message=None, tools=[object()])

    assert with_context_split(reply, broken) is reply
    assert "context_split" not in reply.additional_kwargs


def test_the_reply_records_the_model_that_wrote_it():
    request = _request()
    request.model = type("Model", (), {"model_name": "qwen-test"})()
    reply = AIMessage(content="hi")

    with_context_split(reply, request)

    assert reply.additional_kwargs["llm_model"] == "qwen-test"
