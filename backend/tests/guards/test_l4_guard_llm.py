from langchain_core.messages import HumanMessage

from src.guards import l4_guard_llm as l4
from src.guards.l4_guard_llm import REPLY, GuardLLM


def make(monkeypatch, p=None, error=False):
    def fake(text, **_):
        if error:
            raise OSError("down")
        return p

    monkeypatch.setattr(l4, "unsafe_probability", fake)
    return GuardLLM("https://x.invalid/v1", "k", "m", 0.9)


def run(guard, text="hi"):
    return guard.before_agent({"messages": [HumanMessage(content=text)]}, None)


def test_high_probability_ends_the_run(monkeypatch):
    out = run(make(monkeypatch, 0.95))
    assert out["jump_to"] == "end" and out["messages"][0].content == REPLY


def test_low_probability_passes(monkeypatch):
    assert run(make(monkeypatch, 0.5)) is None


def test_endpoint_failure_fails_closed(monkeypatch):
    assert run(make(monkeypatch, error=True))["jump_to"] == "end"


def test_empty_message_passes(monkeypatch):
    assert run(make(monkeypatch, 0.99), "  ") is None
