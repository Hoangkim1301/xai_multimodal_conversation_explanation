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


async def main() -> None:
    settings = load_settings()
    app = AsyncApp(token=settings.bot_token)
    gateway = Gateway(app, settings, AgentClient(settings.langgraph_url, settings.assistant_id))
    await gateway.start()
    await AsyncSocketModeHandler(app, settings.app_token).start_async()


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
