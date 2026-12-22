"""Runtime settings saved from the app's Settings window.

Precedence (highest first):

1. The setup file ``<SIMXAI_DATA_DIR>/config/llm.json`` written by ``POST /setup/llm``.
2. Environment variables / ``.env`` (``LLM_PROVIDER``, ``LLM_BASE_URL``, ``LLM_API_KEY``,
   ``AGENT_MODEL``) as loaded by :mod:`src.config.settings`.

Other settings changed in the window are saved to ``<SIMXAI_DATA_DIR>/config/app.json``. That file
holds only the values the user changed; every other one still comes from the environment.

The FastAPI process and the LangGraph server are separate processes that share the data volume.
The file is re-read whenever its mtime or size changes, so a change saved in the setup window is
picked up by both processes on the next LLM call without a restart.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import tempfile
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from src.config.settings import settings

logger = logging.getLogger(__name__)

SUPPORTED_PROVIDERS = ("openai-compatible",)
_PROVIDER_ALIASES = {"openai": "openai-compatible", "openai_compatible": "openai-compatible"}
_SETUP_FILE_NAME = "llm.json"
_APP_FILE_NAME = "app.json"

_cache_lock = threading.Lock()
_cache: tuple[tuple[int, int], LLMConfig] | None = None


@dataclass(frozen=True)
class LLMConfig:
    """Resolved LLM connection settings."""

    provider: str
    base_url: str
    api_key: str | None
    agent_model: str


PLACEHOLDER_API_KEY = "not-needed"


def client_api_key(config: LLMConfig) -> str:
    """API key to pass to a client library.

    A server without authentication (for example vLLM started without --api-key) still needs
    a non-empty value for the client, so a placeholder is used.
    """
    return config.api_key or PLACEHOLDER_API_KEY


def _flag(name: str) -> bool:
    """A feature switch: the value saved in the Settings window, else the environment."""
    saved = saved_app_settings().get(name)
    return saved if isinstance(saved, bool) else getattr(settings, name)


def rag_enabled() -> bool:
    """Whether the document-RAG plugin is on (``RAG_ENABLED``, default false)."""
    return settings.rag_enabled


def genui_enabled() -> bool:
    """Whether the generative UI tool is on (``GENUI_ENABLED``, default false)."""
    return _flag("genui_enabled")


def genui_widgets_enabled() -> bool:
    """Whether the widget tools are on (``GENUI_WIDGETS_ENABLED``, default false)."""
    return _flag("genui_widgets_enabled")


def guard_layers() -> list[str]:
    """Guard layers that are on (``GUARD_LAYERS``, comma separated, default none)."""
    return [name.strip().upper() for name in settings.guard_layers.split(",") if name.strip()]


def coding_enabled() -> bool:
    """Whether the coding plugin (bash tool) is on (``CODING_ENABLED``, default false)."""
    return settings.coding_enabled


def subagents_enabled() -> bool:
    """Whether the subagents plugin (task tool) is on (``SUBAGENTS_ENABLED``, default false)."""
    return _flag("subagents_enabled")


def memory_enabled() -> bool:
    """Whether the memory plugin is on (``MEMORY_ENABLED``, default false)."""
    return _flag("memory_enabled")


def mcp_enabled() -> bool:
    """Whether the MCP client plugin is on (``MCP_ENABLED``, default false)."""
    return settings.mcp_enabled


@dataclass(frozen=True)
class HardeningConfig:
    """Built-in middleware switches (docs/adr/0013). Zero or empty means that middleware is off."""

    model_retries: int
    tool_retries: int
    tool_call_limit: int
    summarize: bool
    summarize_tokens: int
    summarize_keep: int


def hardening_config() -> HardeningConfig:
    """The HARDEN_* settings (read once when the agent is built)."""
    return HardeningConfig(
        model_retries=settings.harden_model_retries,
        tool_retries=settings.harden_tool_retries,
        tool_call_limit=settings.harden_tool_call_limit,
        summarize=settings.harden_summarize,
        summarize_tokens=settings.harden_summarize_tokens,
        summarize_keep=settings.harden_summarize_keep,
    )


def normalize_provider(value: str) -> str:
    """Return the canonical provider name or raise ``ValueError``."""
    cleaned = (value or "").strip().lower()
    cleaned = _PROVIDER_ALIASES.get(cleaned, cleaned)
    if cleaned not in SUPPORTED_PROVIDERS:
        allowed = ", ".join(SUPPORTED_PROVIDERS)
        raise ValueError(f"Unsupported LLM provider {value!r}. Use one of: {allowed}.")
    return cleaned


def setup_file_path() -> Path | None:
    """Path of the saved setup file, or ``None`` when no data directory is configured."""
    data_dir = settings.simxai_data_dir.strip()
    if not data_dir:
        return None
    return Path(data_dir) / "config" / _SETUP_FILE_NAME


def _explicit_settings_fields() -> set[str]:
    """Settings fields supplied by the environment or ``.env`` rather than their defaults."""
    return set(settings.model_fields_set)


def environment_configured() -> bool:
    """True when the LLM connection was explicitly set through env vars or ``.env``."""
    provided = _explicit_settings_fields()
    return (
        "agent_model" in provided
        and "llm_base_url" in provided
        and bool(settings.agent_model.strip())
        and bool(settings.llm_base_url.strip())
    )


def _environment_config() -> LLMConfig:
    try:
        provider = normalize_provider(settings.llm_provider)
    except ValueError as exc:
        # Keep the raw name so the config still loads; llm_factory builds the same client.
        logger.warning("LLM_PROVIDER is not a supported provider: %s", exc)
        provider = settings.llm_provider.lower().strip()
    return LLMConfig(
        provider=provider,
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key or None,
        agent_model=settings.effective_agent_model,
    )


def _read_saved_config(path: Path) -> LLMConfig | None:
    global _cache
    try:
        stat = path.stat()
    except FileNotFoundError:
        _cache = None
        return None

    signature = (stat.st_mtime_ns, stat.st_size)
    with _cache_lock:
        if _cache is not None and _cache[0] == signature:
            return _cache[1]

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        config = LLMConfig(
            provider=normalize_provider(str(data["provider"])),
            base_url=str(data["base_url"]).strip().rstrip("/"),
            api_key=(str(data.get("api_key") or "").strip() or None),
            agent_model=str(data["agent_model"]).strip(),
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.error("Ignoring unreadable LLM setup file %s: %s", path, exc)
        return None

    with _cache_lock:
        _cache = (signature, config)
    return config


def saved_config() -> LLMConfig | None:
    """The config saved by the setup window, or ``None`` if none has been saved."""
    path = setup_file_path()
    if path is None:
        return None
    return _read_saved_config(path)


def llm_config() -> LLMConfig:
    """The effective LLM configuration. Call this per use, never cache the result."""
    return saved_config() or _environment_config()


def config_source() -> str:
    """Where the effective configuration comes from: ``saved``, ``environment`` or ``none``."""
    if saved_config() is not None:
        return "saved"
    if environment_configured():
        return "environment"
    return "none"


def save_llm_config(config: LLMConfig) -> Path:
    """Atomically write ``config`` to the setup file and return its path.

    Raises ``RuntimeError`` when no data directory is configured.
    """
    path = setup_file_path()
    if path is None:
        raise RuntimeError("SIMXAI_DATA_DIR is not set, so the LLM settings cannot be saved.")

    payload = {
        "provider": config.provider,
        "base_url": config.base_url,
        "api_key": config.api_key or "",
        "agent_model": config.agent_model,
        "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    _write_json_atomic(path, payload)

    global _cache
    with _cache_lock:
        _cache = None
    return path


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".cfg-", suffix=".json.tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        # Windows ignores POSIX modes; the volume is private to the container anyway.
        with contextlib.suppress(OSError):
            os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def app_settings_path() -> Path | None:
    """Path of the saved app settings, or ``None`` when no data directory is configured."""
    path = setup_file_path()
    return None if path is None else path.with_name(_APP_FILE_NAME)


def saved_app_settings() -> dict:
    """The values changed in the Settings window; empty when nothing was saved."""
    path = app_settings_path()
    if path is None:
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        logger.error("Ignoring unreadable settings file %s: %s", path, exc)
        return {}
    return data if isinstance(data, dict) else {}


def save_app_settings(changes: dict) -> None:
    """Merge ``changes`` into the saved app settings.

    Raises ``RuntimeError`` when no data directory is configured.
    """
    path = app_settings_path()
    if path is None:
        raise RuntimeError("SIMXAI_DATA_DIR is not set, so the settings cannot be saved.")
    _write_json_atomic(path, {**saved_app_settings(), **changes})


def llm_vision() -> bool:
    """Whether chat images are sent to the model (``LLM_VISION``, on unless set to false)."""
    saved = saved_app_settings().get("llm_vision")
    if isinstance(saved, bool):
        return saved
    return settings.llm_vision is not False


def context_window() -> int:
    """The chat model's context window in tokens (``LLM_CONTEXT_WINDOW``)."""
    saved = saved_app_settings().get("llm_context_window")
    if isinstance(saved, int) and saved > 0:
        return saved
    return settings.llm_context_window
