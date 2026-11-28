"""Liveness reporting: a health file for Docker and an optional heartbeat ping URL.

The gateway counts as healthy only when Slack's Socket Mode connection is up and the
LangGraph server answers. A dead process, a dropped Slack connection and a dead agent all
stop the reports, so an external monitor (or Docker) notices.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

import httpx

log = logging.getLogger("slack_gateway")

HealthCheck = Callable[[], Awaitable[bool]]


async def report_once(check: HealthCheck, url: str, health_file: Path | None) -> bool:
    """Run one health check, then touch the file and ping the URL only when healthy."""
    try:
        healthy = await check()
    except Exception:  # noqa: BLE001 - a failing check means unhealthy, never a crash
        log.warning("Health check raised", exc_info=True)
        healthy = False
    if not healthy:
        log.warning("Gateway unhealthy; not reporting")
        return False
    if health_file is not None:
        health_file.write_text(str(time.time()), encoding="utf-8")
    if url:
        try:
            async with httpx.AsyncClient(timeout=10) as http:
                (await http.get(url)).raise_for_status()
        except httpx.HTTPError:
            log.warning("Heartbeat ping failed", exc_info=True)
    return True


async def run_reporter(
    check: HealthCheck, url: str, health_file: Path | None, interval: float
) -> None:
    """Report health every ``interval`` seconds until cancelled."""
    while True:
        await report_once(check, url, health_file)
        await asyncio.sleep(interval)
