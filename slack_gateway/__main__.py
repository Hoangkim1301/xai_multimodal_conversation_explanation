"""Entry point: ``python -m slack_gateway`` from the repo root."""

from __future__ import annotations

import asyncio
import logging
import sys

from slack_bolt.adapter.socket_mode.async_handler import AsyncSocketModeHandler
from slack_bolt.async_app import AsyncApp

from .agent import AgentClient
from .app import Gateway
from .config import ConfigError, load_settings
from .health import run_reporter


async def main() -> None:
    settings = load_settings()
    app = AsyncApp(token=settings.bot_token)
    gateway = Gateway(app, settings, AgentClient(settings.langgraph_url, settings.assistant_id))
    await gateway.start()
    handler = AsyncSocketModeHandler(app, settings.app_token)
    reporter = None
    if settings.heartbeat_url or settings.health_file:
        reporter = asyncio.create_task(
            run_reporter(
                lambda: gateway.is_healthy(handler.client),
                settings.heartbeat_url,
                settings.health_file,
                settings.report_interval,
            )
        )
    try:
        await handler.start_async()
    finally:
        if reporter:
            reporter.cancel()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    try:
        asyncio.run(main())
    except (ConfigError, RuntimeError) as exc:
        sys.exit(f"slack_gateway: {exc}")
    except KeyboardInterrupt:
        pass
