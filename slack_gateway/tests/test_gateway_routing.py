import asyncio
from types import SimpleNamespace

from slack_gateway.agent import AgentTurn
from slack_gateway.app import ERROR_TEXT, Gateway
from slack_gateway.config import Settings
from slack_gateway.sessions import session_thread_id

BOT = "UBOT"


class FakeSlackClient:
    def __init__(self) -> None:
        self.posts: list[dict] = []
        self.uploads: list[dict] = []
        self.reactions: list[tuple[str, str]] = []

    async def auth_test(self):
        return {"user_id": BOT}

    async def users_info(self, user):
        return {"user": {"name": user, "profile": {"display_name": "Alice"}}}

    async def chat_postMessage(self, **kwargs):
        self.posts.append(kwargs)

    async def files_upload_v2(self, **kwargs):
        self.uploads.append(kwargs)

    async def reactions_add(self, **kwargs):
        self.reactions.append(("add", kwargs["timestamp"]))

    async def reactions_remove(self, **kwargs):
        self.reactions.append(("remove", kwargs["timestamp"]))


class FakeApp:
    def __init__(self) -> None:
        self.client = FakeSlackClient()

    def event(self, _name):
        return lambda fn: fn


class FakeAgent:
    def __init__(self, known: set[str] | None = None, fail: bool = False) -> None:
        self.known = known or set()
        self.fail = fail
        self.asked: list[tuple[str, str]] = []

    async def thread_exists(self, thread_id):
        return thread_id in self.known

    async def check_server(self):
        return None

    async def ask(self, thread_id, text):
        if self.fail:
            raise RuntimeError("boom")
        self.asked.append((thread_id, text))
        return AgentTurn(text="**Answer**", images=[("get_local_explanation", b"png")])


def _gateway(agent: FakeAgent):
    app = FakeApp()
    settings = Settings("b", "a", frozenset({"C1"}), "http://x", "xai_agent")
    gateway = Gateway(app, settings, agent)
    gateway._bot_user_id = BOT
    return gateway, app


def _event(**overrides):
    event = {"channel": "C1", "user": "U1", "ts": "10.0", "text": f"<@{BOT}> hi"}
    event.update(overrides)
    return event


BODY = {"team_id": "T1"}


def test_top_level_mention_starts_session_and_posts_text_then_image():
    agent = FakeAgent()
    gateway, app = _gateway(agent)
    asyncio.run(gateway.on_mention(_event(), BODY))
    thread_id = session_thread_id("T1", "C1", "10.0")
    assert agent.asked == [(thread_id, "[Alice]: hi")]
    assert app.client.posts[0]["thread_ts"] == "10.0"
    assert app.client.posts[0]["text"] == "*Answer*"
    assert app.client.uploads[0]["thread_ts"] == "10.0"
    assert app.client.reactions == [("add", "10.0"), ("remove", "10.0")]


def test_mention_in_other_channel_is_ignored():
    agent = FakeAgent()
    gateway, app = _gateway(agent)
    asyncio.run(gateway.on_mention(_event(channel="C9"), BODY))
    assert agent.asked == [] and app.client.posts == []


def test_reply_in_known_session_needs_no_mention():
    thread_id = session_thread_id("T1", "C1", "10.0")
    agent = FakeAgent(known={thread_id})
    gateway, _ = _gateway(agent)
    reply = _event(ts="11.0", thread_ts="10.0", text="what if age is 40?")
    asyncio.run(gateway.on_message(reply, BODY))
    assert agent.asked == [(thread_id, "[Alice]: what if age is 40?")]


def test_reply_in_unknown_thread_is_ignored():
    agent = FakeAgent()
    gateway, app = _gateway(agent)
    asyncio.run(gateway.on_message(_event(ts="11.0", thread_ts="10.0", text="hello"), BODY))
    assert agent.asked == [] and app.client.posts == []


def test_message_handler_skips_top_level_bots_subtypes_and_mentions():
    agent = FakeAgent(known={session_thread_id("T1", "C1", "10.0")})
    gateway, _ = _gateway(agent)
    for event in (
        _event(text="no thread"),
        _event(ts="11.0", thread_ts="10.0", bot_id="B1", text="from bot"),
        _event(ts="11.0", thread_ts="10.0", subtype="message_changed", text="edit"),
        _event(ts="11.0", thread_ts="10.0", text=f"<@{BOT}> mention handled elsewhere"),
    ):
        asyncio.run(gateway.on_message(event, BODY))
    assert agent.asked == []


def test_agent_failure_posts_short_error_and_clears_reaction():
    gateway, app = _gateway(FakeAgent(fail=True))
    asyncio.run(gateway.on_mention(_event(), BODY))
    assert [p["text"] for p in app.client.posts] == [ERROR_TEXT]
    assert app.client.reactions[-1] == ("remove", "10.0")
