"""Slack event handlers (Socket Mode). All agent behavior stays on the LangGraph server."""

from __future__ import annotations

import logging
from typing import Any

from slack_bolt.async_app import AsyncApp

from .agent import AgentClient
from .config import Settings
from .formatting import split_text, strip_mention, to_slack_mrkdwn
from .sessions import SessionLocks, session_thread_id

log = logging.getLogger("slack_gateway")

WORKING_REACTION = "hourglass_flowing_sand"
ERROR_TEXT = "Something went wrong while answering. Please try again."
EMPTY_TEXT = "Ask me a question about the model, for example: what does it predict for this input?"


class Gateway:
    """Routes Slack messages to Sessions and posts the agent's answer back."""

    def __init__(self, app: AsyncApp, settings: Settings, agent: AgentClient) -> None:
        self._app = app
        self._settings = settings
        self._agent = agent
        self._locks = SessionLocks()
        self._known_sessions: set[str] = set()
        self._names: dict[str, str] = {}
        self._bot_user_id = ""
        app.event("app_mention")(self.on_mention)
        app.event("message")(self.on_message)

    async def start(self) -> None:
        auth = await self._app.client.auth_test()
        self._bot_user_id = auth["user_id"]
        await self._agent.check_server()
        log.info(
            "Gateway ready as %s; allowed channels: %s",
            self._bot_user_id,
            ", ".join(sorted(self._settings.allowed_channels)),
        )

    async def is_healthy(self, socket_client: Any) -> bool:
        """Healthy means Slack's Socket Mode connection is up and the agent server answers."""
        if not await socket_client.is_connected():
            return False
        try:
            await self._agent.check_server()
        except RuntimeError:
            return False
        return True

    def _allowed(self, channel: str) -> bool:
        return channel in self._settings.allowed_channels

    async def on_mention(self, event: dict[str, Any], body: dict[str, Any]) -> None:
        """A mention starts a Session (top level) or continues one (inside a Slack thread)."""
        channel = event["channel"]
        if not self._allowed(channel) or event.get("bot_id"):
            return
        thread_ts = event.get("thread_ts") or event["ts"]
        text = strip_mention(event.get("text", ""), self._bot_user_id)
        await self._handle(event, body, channel, thread_ts, text)

    async def on_message(self, event: dict[str, Any], body: dict[str, Any]) -> None:
        """Replies inside a Session's Slack thread need no new mention."""
        channel = event.get("channel", "")
        thread_ts = event.get("thread_ts")
        if (
            not self._allowed(channel)
            or event.get("subtype")
            or event.get("bot_id")
            or not thread_ts
            or thread_ts == event.get("ts")
            or f"<@{self._bot_user_id}>" in event.get("text", "")  # on_mention handles it
        ):
            return
        team = self._team(event, body)
        thread_id = session_thread_id(team, channel, thread_ts)
        if thread_id not in self._known_sessions:
            if not await self._agent.thread_exists(thread_id):
                return
            self._known_sessions.add(thread_id)
        await self._handle(event, body, channel, thread_ts, event.get("text", "").strip())

    @staticmethod
    def _team(event: dict[str, Any], body: dict[str, Any]) -> str:
        return str(body.get("team_id") or event.get("team") or "")

    async def _display_name(self, user_id: str) -> str:
        if user_id not in self._names:
            try:
                info = await self._app.client.users_info(user=user_id)
                profile = info["user"].get("profile", {})
                self._names[user_id] = (
                    profile.get("display_name")
                    or profile.get("real_name")
                    or info["user"].get("name")
                    or user_id
                )
            except Exception:  # noqa: BLE001 - attribution is best effort
                log.warning("users_info failed for %s", user_id, exc_info=True)
                self._names[user_id] = user_id
        return self._names[user_id]

    async def _handle(
        self, event: dict[str, Any], body: dict[str, Any], channel: str, thread_ts: str, text: str
    ) -> None:
        client = self._app.client
        if not text:
            await client.chat_postMessage(channel=channel, thread_ts=thread_ts, text=EMPTY_TEXT)
            return
        thread_id = session_thread_id(self._team(event, body), channel, thread_ts)
        self._known_sessions.add(thread_id)
        speaker = await self._display_name(event.get("user", ""))
        await self._react(client.reactions_add, channel, event["ts"])
        try:
            async with self._locks.get(thread_id):  # FIFO per Session
                turn = await self._agent.ask(thread_id, f"[{speaker}]: {text}")
            await self._post_turn(channel, thread_ts, turn)
        except Exception:  # noqa: BLE001 - never leak details into the channel
            log.exception("Agent turn failed (thread %s)", thread_id)
            await client.chat_postMessage(channel=channel, thread_ts=thread_ts, text=ERROR_TEXT)
        finally:
            await self._react(client.reactions_remove, channel, event["ts"])

    async def _react(self, method: Any, channel: str, ts: str) -> None:
        try:
            await method(channel=channel, timestamp=ts, name=WORKING_REACTION)
        except Exception:  # noqa: BLE001 - the reaction is cosmetic
            log.debug("Reaction update failed", exc_info=True)

    async def _post_turn(self, channel: str, thread_ts: str, turn: Any) -> None:
        client = self._app.client
        text = to_slack_mrkdwn(turn.text) if turn.text else ""
        for chunk in split_text(text) or ["(The agent returned no text.)"]:
            await client.chat_postMessage(channel=channel, thread_ts=thread_ts, text=chunk)
        for tool_name, png in turn.images:
            await client.files_upload_v2(
                channel=channel,
                thread_ts=thread_ts,
                content=png,
                filename=f"{tool_name}.png",
                title=tool_name.replace("_", " "),
            )
