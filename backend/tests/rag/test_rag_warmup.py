"""Cold start: the store is opened in the background once the probe passes (about 7 s cold,
longer than RAG_TOOL_TIMEOUT_S). The warm-up never blocks its caller and never builds twice."""

import asyncio
import logging
import threading
import time

import pytest
from src.agent.plugins import PluginUnavailable
from src.rag import plugin as rag_plugin
from src.rag import service


@pytest.fixture
def builds(monkeypatch):
    """A fake store build that waits on ``gate``; ``calls`` counts the builds."""
    state = {"calls": 0, "gate": threading.Event(), "error": None}
    monkeypatch.setattr(service, "_runtime", None)

    def fake_build():
        state["calls"] += 1
        assert state["gate"].wait(timeout=5), "the test never opened the gate"
        if state["error"] is not None:
            raise state["error"]
        return service.RagRuntime(store=object(), embedder=None, chunker=None)

    monkeypatch.setattr(service, "_build_runtime", fake_build)
    return state


def test_warm_returns_before_the_store_is_built(builds):
    started = time.monotonic()
    thread = service.warm_in_background()

    assert time.monotonic() - started < 1.0
    assert thread.is_alive()  # the build is still waiting on the gate

    builds["gate"].set()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert service._runtime is not None
    assert builds["calls"] == 1


def test_a_search_during_the_warm_waits_for_the_same_build(builds):
    warm = service.warm_in_background()
    found = {}
    waiter = threading.Thread(target=lambda: found.update(runtime=service.runtime()))
    waiter.start()

    builds["gate"].set()
    waiter.join(timeout=5)
    warm.join(timeout=5)

    assert builds["calls"] == 1
    assert found["runtime"] is service._runtime


async def test_warm_does_not_block_a_running_event_loop(builds):
    thread = service.warm_in_background()
    ticks = 0
    for _ in range(5):  # the loop keeps running while the build waits on the gate
        await asyncio.sleep(0.01)
        ticks += 1

    builds["gate"].set()
    thread.join(timeout=5)
    assert ticks == 5
    assert builds["calls"] == 1


def test_a_store_that_is_down_is_logged_and_retried_on_next_use(builds, caplog):
    builds["error"] = service.RagUnavailable("store down")
    builds["gate"].set()

    with caplog.at_level(logging.WARNING, logger=service.__name__):
        service.warm_in_background().join(timeout=5)

    assert "not warmed up" in caplog.text
    assert service._runtime is None

    builds["error"] = None
    runtime = service.runtime()

    assert builds["calls"] == 2
    assert runtime is service._runtime


def test_an_unexpected_build_error_is_logged_not_raised(builds, caplog):
    builds["error"] = ValueError("bad index")
    builds["gate"].set()

    with caplog.at_level(logging.ERROR, logger=service.__name__):
        thread = service.warm_in_background()
        thread.join(timeout=5)

    assert not thread.is_alive()
    assert "warm-up failed" in caplog.text
    assert service._runtime is None


def test_startup_check_warms_the_store_once_the_probe_passes(monkeypatch):
    calls = []
    monkeypatch.setattr(service, "probe", lambda: None)
    monkeypatch.setattr(service, "warm_in_background", lambda: calls.append("warm"))

    rag_plugin._startup_check()

    assert calls == ["warm"]


def test_startup_check_does_not_warm_when_the_store_is_unreachable(monkeypatch):
    calls = []

    def unreachable():
        raise service.RagUnavailable("document store is unreachable")

    monkeypatch.setattr(service, "probe", unreachable)
    monkeypatch.setattr(service, "warm_in_background", lambda: calls.append("warm"))

    with pytest.raises(PluginUnavailable, match="unreachable"):
        rag_plugin._startup_check()
    assert calls == []
