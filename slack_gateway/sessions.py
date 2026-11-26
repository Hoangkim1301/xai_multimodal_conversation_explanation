"""Session identity and per-Session ordering.

A Session is one Slack thread bound to one LangGraph thread. The LangGraph thread id
is derived from the Slack ids, so it survives gateway restarts without a mapping table.
"""

from __future__ import annotations

import asyncio
import uuid

_NAMESPACE = uuid.UUID("5f0c1c0e-5a1e-4c52-9c43-6f4a1d7e2b10")


def session_thread_id(team: str, channel: str, thread_ts: str) -> str:
    """Return the deterministic LangGraph thread id for a Slack thread."""
    return str(uuid.uuid5(_NAMESPACE, f"slack:{team}:{channel}:{thread_ts}"))


class SessionLocks:
    """One lock per Session; ``asyncio.Lock`` wakes waiters in FIFO order."""

    def __init__(self) -> None:
        self._locks: dict[str, asyncio.Lock] = {}

    def get(self, thread_id: str) -> asyncio.Lock:
        return self._locks.setdefault(thread_id, asyncio.Lock())
