"""Runtime settings saved from the app's Settings window.

Precedence (highest first):

1. The ``llm`` section of ``<SIMXAI_DATA_DIR>/simxai.json``, written by ``POST /setup/llm``.
2. Environment variables / ``.env`` (``LLM_PROVIDER``, ``LLM_BASE_URL``, ``LLM_API_KEY``,
   ``AGENT_MODEL``) as loaded by :mod:`src.config.settings`.

Other settings changed in the window are saved to the ``settings`` section of the same file. It
holds only the values the user changed; every other one still comes from the environment. Until that
file exists, the older ``config/llm.json`` and ``config/app.json`` are read.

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
_FILE_NAME = "simxai.json"
# Section of simxai.json -> the file that held it before.
_LEGACY_FILES = {"llm": "llm.json", "settings": "app.json"}

_cache_lock = threading.Lock()
_cache: tuple[tuple[Path, int, int], dict] | None = None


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


_reported_overrides: set[str] = set()


def _note_override(field: str, saved: object) -> None:
    """Log once that a saved value wins over one set in the environment or ``.env``.

    Only the setting's name is logged, never a value: one of them is the API key.
    """
    if field in _reported_overrides or field not in _explicit_settings_fields():
        return
    env = getattr(settings, field)
    if isinstance(env, str):
        env = env.strip().rstrip("/")
    if env in (None, "") or env == saved:
        return
    _reported_overrides.add(field)
    logger.warning(
        "%s is taken from %s; the value in the environment or .env is ignored.",
        field.upper(),
        setup_file_path(),
    )


def _flag(name: str) -> bool:
    """A feature switch: the value saved in the Settings window, else the environment."""
    saved = saved_app_settings().get(name)
    if isinstance(saved, bool):
        _note_override(name, saved)
        return saved
    return getattr(settings, name)


def rag_enabled() -> bool:
    """Whether the document-RAG plugin is on (``RAG_ENABLED``, default false)."""
    return _flag("rag_enabled")


def rag_available() -> bool:
    """Whether a document store is configured, so RAG can be switched on in the Settings window."""
    return bool(settings.rag_database_url.strip())


def thinking_enabled() -> bool:
    """Whether the chat model reasons before it answers. On until switched off."""
    saved = saved_app_settings().get("thinking_enabled")
    return saved if isinstance(saved, bool) else True


def supports_thinking_toggle(model: str | None = None) -> bool:
    """Whether ``model`` (default: the configured one) lets a request switch thinking off."""
    name = (model or llm_config().agent_model).strip().lower().rsplit("/", 1)[-1]
    return name.startswith("qwen-3.8-27b") or name.startswith("qwen3.8-27b")


@dataclass(frozen=True)
class EmbeddingConfig:
    """Where document embeddings come from. An empty ``model`` means keyword search only."""

    mode: str  # "llm" (the chat server), "custom" (another server) or "none"
    model: str
    base_url: str = ""  # empty: the chat server's address
    api_key: str | None = None
    use_llm_key: bool = True  # never true for a server entered in the Settings window


def embedding_config() -> EmbeddingConfig:
    """The value saved in the Settings window, else ``RAG_EMBED_MODEL`` and its base URL."""
    saved = _saved_data().get("embedding")
    if isinstance(saved, dict):
        mode = saved.get("mode")
        model = str(saved.get("model") or "").strip()
        if mode == "none":
            return EmbeddingConfig(mode="none", model="")
        if mode == "llm" and model:
            return EmbeddingConfig(mode="llm", model=model)
        base_url = str(saved.get("base_url") or "").strip().rstrip("/")
        if mode == "custom" and model and base_url:
            return EmbeddingConfig(
                mode="custom",
                model=model,
                base_url=base_url,
                api_key=str(saved.get("api_key") or "").strip() or None,
                use_llm_key=False,
            )
    model = settings.rag_embed_model.strip()
    base_url = settings.rag_embed_base_url.strip()
    mode = "none" if not model else "custom" if base_url else "llm"
    return EmbeddingConfig(mode=mode, model=model, base_url=base_url)


def saved_embedding() -> dict:
    saved = _saved_data().get("embedding")
    return saved if isinstance(saved, dict) else {}


def save_embedding(value: dict) -> None:
    """Replace the saved embedding settings; ``{}`` goes back to the environment values."""
    _save_section("embedding", value)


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


def mcp_servers() -> list[dict[str, str]]:
    """Name and transport of each server in ``MCP_CONFIG``; empty when it cannot be read.

    Commands, URLs and headers are left out: they can hold tokens.
    """
    path = Path(settings.mcp_config.strip()).expanduser()
    if not path.is_absolute():
        return []
    try:
        servers = json.loads(path.read_text(encoding="utf-8"))["mcpServers"]
        return [
            {"name": name, "transport": "stdio" if "command" in server else "http"}
            for name, server in servers.items()
        ]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return []


def _mcp_config_file() -> tuple[Path, dict]:
    """The ``MCP_CONFIG`` path and its content, ready to be changed.

    Raises ``RuntimeError`` when the file cannot be used, so it is never overwritten.
    """
    path = Path(settings.mcp_config.strip()).expanduser()
    if not path.is_absolute():
        raise RuntimeError("MCP_CONFIG must be an absolute path.")
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return path, {"mcpServers": {}}
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"{path} cannot be read. Fix or delete the file first.") from exc
    if not isinstance(config, dict) or not isinstance(config.get("mcpServers", {}), dict):
        raise RuntimeError(f'{path} has no "mcpServers" object. Fix or delete the file first.')
    config.setdefault("mcpServers", {})
    return path, config


def add_mcp_server(name: str, server: dict) -> None:
    """Add one server to ``MCP_CONFIG``. Raises ``ValueError`` when the name is taken."""
    path, config = _mcp_config_file()
    if name in config["mcpServers"]:
        raise ValueError(f"A server named {name!r} already exists.")
    config["mcpServers"][name] = server
    _write_json_atomic(path, config)


def remove_mcp_server(name: str) -> None:
    """Remove a URL server from ``MCP_CONFIG``.

    Raises ``KeyError`` when there is none, and ``ValueError`` for a server that runs a command:
    those are added by editing the file, so they are removed there too.
    """
    path, config = _mcp_config_file()
    if "command" in config["mcpServers"][name]:
        raise ValueError(f"{name!r} runs a command. Remove it by editing {path}.")
    del config["mcpServers"][name]
    _write_json_atomic(path, config)


def mcp_slack_conflict() -> bool:
    """A stdio server runs a command on this machine, so the Slack gateway must be off."""
    slack = os.environ.get("SLACK_GATEWAY_ENABLED", "").strip().lower()
    return slack not in ("false", "0", "no", "off") and any(
        server["transport"] == "stdio" for server in mcp_servers()
    )


def mcp_enabled() -> bool:
    """Whether the MCP client plugin is on (``MCP_ENABLED``, default false).

    ``scripts/start-system.ps1`` checks the Slack rule for the environment value only, so a value
    switched on in the Settings window is checked here.
    """
    if not _flag("mcp_enabled"):
        return False
    return settings.mcp_enabled or not mcp_slack_conflict()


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
    """Path of ``simxai.json``, or ``None`` when no data directory is configured."""
    data_dir = settings.simxai_data_dir.strip()
    if not data_dir:
        return None
    return Path(data_dir) / _FILE_NAME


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


def _read_json(path: Path) -> dict:
    """The object in ``path``; empty when the file is missing or unreadable."""
    global _cache
    try:
        stat = path.stat()
    except FileNotFoundError:
        return {}

    signature = (path, stat.st_mtime_ns, stat.st_size)
    with _cache_lock:
        if _cache is not None and _cache[0] == signature:
            return _cache[1]

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.error("Ignoring unreadable settings file %s: %s", path, exc)
        return {}
    if not isinstance(data, dict):
        return {}

    with _cache_lock:
        _cache = (signature, data)
    return data


def _saved_data() -> dict:
    """The sections of ``simxai.json``, or of the older files while it does not exist."""
    path = setup_file_path()
    if path is None:
        return {}
    if path.exists():
        return _read_json(path)
    legacy = path.parent / "config"
    return {section: _read_json(legacy / name) for section, name in _LEGACY_FILES.items()}


def _save_section(section: str, value: dict) -> Path:
    """Atomically replace one section of ``simxai.json`` and return the file's path."""
    global _cache
    path = setup_file_path()
    if path is None:
        raise RuntimeError("SIMXAI_DATA_DIR is not set, so the settings cannot be saved.")
    _write_json_atomic(path, {**_saved_data(), section: value})
    with _cache_lock:
        _cache = None
    return path


def saved_config() -> LLMConfig | None:
    """The config saved by the setup window, or ``None`` if none has been saved."""
    data = _saved_data().get("llm")
    if not data:
        return None
    try:
        return LLMConfig(
            provider=normalize_provider(str(data["provider"])),
            base_url=str(data["base_url"]).strip().rstrip("/"),
            api_key=(str(data.get("api_key") or "").strip() or None),
            agent_model=str(data["agent_model"]).strip(),
        )
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        logger.error("Ignoring unreadable LLM settings in %s: %s", setup_file_path(), exc)
        return None


def llm_config() -> LLMConfig:
    """The effective LLM configuration. Call this per use, never cache the result."""
    saved = saved_config()
    if saved is None:
        return _environment_config()
    _note_override("llm_provider", saved.provider)
    _note_override("llm_base_url", saved.base_url)
    _note_override("llm_api_key", saved.api_key)
    _note_override("agent_model", saved.agent_model)
    return saved


def config_source() -> str:
    """Where the effective configuration comes from: ``saved``, ``environment`` or ``none``."""
    if saved_config() is not None:
        return "saved"
    if environment_configured():
        return "environment"
    return "none"


def save_llm_config(config: LLMConfig) -> Path:
    """Save ``config`` as the LLM connection and return the settings file's path.

    Raises ``RuntimeError`` when no data directory is configured.
    """
    return _save_section(
        "llm",
        {
            "provider": config.provider,
            "base_url": config.base_url,
            "api_key": config.api_key or "",
            "agent_model": config.agent_model,
            "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
    )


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


def saved_app_settings() -> dict:
    """The values changed in the Settings window; empty when nothing was saved."""
    saved = _saved_data().get("settings")
    return saved if isinstance(saved, dict) else {}


def save_app_settings(changes: dict) -> None:
    """Merge ``changes`` into the saved app settings.

    Raises ``RuntimeError`` when no data directory is configured.
    """
    _save_section("settings", {**saved_app_settings(), **changes})


def llm_vision() -> bool:
    """Whether chat images are sent to the model (``LLM_VISION``, on unless set to false)."""
    saved = saved_app_settings().get("llm_vision")
    if isinstance(saved, bool):
        _note_override("llm_vision", saved)
        return saved
    return settings.llm_vision is not False


def context_window() -> int:
    """The chat model's context window in tokens (``LLM_CONTEXT_WINDOW``)."""
    saved = saved_app_settings().get("llm_context_window")
    if isinstance(saved, int) and saved > 0:
        _note_override("llm_context_window", saved)
        return saved
    return settings.llm_context_window
