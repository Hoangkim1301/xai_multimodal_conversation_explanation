"""Gateway settings, read from the process environment and the repo-root ``.env``."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


class ConfigError(RuntimeError):
    """Raised when a required gateway setting is missing."""


def load_dotenv(path: Path) -> None:
    """Load ``KEY=VALUE`` lines into ``os.environ`` without overriding existing values."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key.strip(), value)


@dataclass(frozen=True)
class Settings:
    bot_token: str
    app_token: str
    allowed_channels: frozenset[str]
    langgraph_url: str
    assistant_id: str
    heartbeat_url: str = ""
    health_file: Path | None = None
    report_interval: float = 60.0


def parse_channels(raw: str) -> frozenset[str]:
    """Split a comma- or space-separated channel ID list."""
    return frozenset(part for part in raw.replace(",", " ").split() if part)


def load_settings() -> Settings:
    """Build settings, refusing to start without tokens or a channel allowlist."""
    load_dotenv(REPO_ROOT / ".env")
    bot_token = os.environ.get("SLACK_BOT_TOKEN", "").strip()
    app_token = os.environ.get("SLACK_APP_TOKEN", "").strip()
    channels = parse_channels(os.environ.get("SLACK_ALLOWED_CHANNELS", ""))
    missing = [
        name
        for name, value in (
            ("SLACK_BOT_TOKEN", bot_token),
            ("SLACK_APP_TOKEN", app_token),
            ("SLACK_ALLOWED_CHANNELS", channels),
        )
        if not value
    ]
    if missing:
        raise ConfigError(f"Missing required setting(s): {', '.join(missing)}")
    port = os.environ.get("AGENT_PORT", "8123")
    health_file = os.environ.get("GATEWAY_HEALTH_FILE", "").strip()
    return Settings(
        bot_token=bot_token,
        app_token=app_token,
        allowed_channels=channels,
        langgraph_url=os.environ.get("LANGGRAPH_URL", f"http://localhost:{port}"),
        assistant_id=os.environ.get("SLACK_ASSISTANT_ID", "xai_agent"),
        heartbeat_url=os.environ.get("GATEWAY_HEARTBEAT_URL", "").strip(),
        health_file=Path(health_file) if health_file else None,
        report_interval=float(os.environ.get("GATEWAY_REPORT_INTERVAL", "60")),
    )
