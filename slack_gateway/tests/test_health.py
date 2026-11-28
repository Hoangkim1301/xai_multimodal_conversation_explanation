import asyncio

from slack_gateway.app import Gateway
from slack_gateway.config import Settings
from slack_gateway.health import report_once

from test_gateway_routing import FakeAgent, FakeApp


def run(coro):
    return asyncio.run(coro)


class FakeSocket:
    def __init__(self, connected: bool) -> None:
        self.connected = connected

    async def is_connected(self) -> bool:
        return self.connected


class DownAgent(FakeAgent):
    async def check_server(self):
        raise RuntimeError("server down")


def make_gateway(agent) -> Gateway:
    settings = Settings(
        bot_token="x", app_token="y", allowed_channels=frozenset({"C1"}),
        langgraph_url="http://x", assistant_id="xai_agent",
    )
    return Gateway(FakeApp(), settings, agent)


def test_healthy_requires_slack_and_agent():
    assert run(make_gateway(FakeAgent()).is_healthy(FakeSocket(True))) is True
    assert run(make_gateway(FakeAgent()).is_healthy(FakeSocket(False))) is False
    assert run(make_gateway(DownAgent()).is_healthy(FakeSocket(True))) is False


def test_report_touches_file_only_when_healthy(tmp_path):
    marker = tmp_path / "healthy"

    async def ok():
        return True

    async def bad():
        return False

    assert run(report_once(bad, "", marker)) is False
    assert not marker.exists()
    assert run(report_once(ok, "", marker)) is True
    assert marker.exists()


def test_report_treats_a_raising_check_as_unhealthy(tmp_path):
    async def boom():
        raise ValueError("x")

    assert run(report_once(boom, "", tmp_path / "healthy")) is False
