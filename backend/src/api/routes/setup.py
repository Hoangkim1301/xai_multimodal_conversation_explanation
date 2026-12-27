"""First-run setup: show and save the LLM connection used by the agent.

- ``GET/POST /setup/preferences`` read and save the model options (``simxai.json``).
- ``GET/POST /setup/features`` switch optional agent features; saving restarts the agent.
- ``GET/POST /setup/embedding`` choose the embedding model for document search.
- ``POST /setup/mcp`` and ``DELETE /setup/mcp/{name}`` add and remove URL-based MCP servers.
- ``GET  /setup/status`` says whether an LLM connection is configured. It never returns the API key.
- ``POST /setup/check`` probes unsaved settings and lists the server's models to choose from.
- ``POST /setup/llm`` probes the endpoint and, when reachable, saves the settings to the data
  volume (``SIMXAI_DATA_DIR/simxai.json``). A blank ``api_key`` keeps the saved key only
  while the address is unchanged, so the key is never sent to another server.

The app has no authentication (see AGENTS.md), so these routes are as open as the rest of the API.
"""

import asyncio
import logging
import shlex
import subprocess
from typing import Literal
from urllib.parse import urlsplit

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.config.runtime_config import (
    LLMConfig,
    add_mcp_server,
    config_source,
    context_window,
    embedding_config,
    genui_enabled,
    genui_widgets_enabled,
    llm_config,
    llm_vision,
    mcp_enabled,
    mcp_servers,
    mcp_slack_conflict,
    memory_enabled,
    normalize_provider,
    rag_available,
    rag_enabled,
    remove_mcp_server,
    save_app_settings,
    save_embedding,
    save_llm_config,
    saved_config,
    saved_embedding,
    setup_file_path,
    subagents_enabled,
    thinking_enabled,
)
from src.config.settings import parse_token_count, settings

router = APIRouter(prefix="/setup", tags=["setup"])

PROBE_TIMEOUT_SECONDS = 10.0
RESTART_TIMEOUT_SECONDS = 45.0
logger = logging.getLogger(__name__)


class SetupStatus(BaseModel):
    configured: bool
    source: str
    persistent: bool
    provider: str | None = None
    base_url: str | None = None
    agent_model: str | None = None
    api_key_set: bool = False


class LLMSetupRequest(BaseModel):
    provider: str = Field(description="openai-compatible")
    base_url: str
    agent_model: str = ""
    """The default chat model. The composer can override it; a blank value keeps the saved one."""
    api_key: str | None = None
    skip_check: bool = False


class ProbeResult(BaseModel):
    reachable: bool
    model_listed: bool | None = None
    message: str
    models: list[str] = []


class LLMCheckRequest(BaseModel):
    provider: str = Field(description="openai-compatible")
    base_url: str
    api_key: str | None = None


class LLMSetupResponse(BaseModel):
    saved: bool
    check: ProbeResult


def _models_url(config: LLMConfig) -> str:
    return f"{config.base_url}/models"


def _listed_model_names(config: LLMConfig, payload: object) -> set[str]:
    if not isinstance(payload, dict):
        return set()
    return {str(item.get("id", "")) for item in payload.get("data", []) if isinstance(item, dict)}


def probe_llm_endpoint(
    config: LLMConfig,
    transport: httpx.BaseTransport | None = None,
    check_model: bool = True,
) -> ProbeResult:
    """Ask the endpoint for its model list to confirm the URL and key work.

    An unknown model name is only a warning: hosted catalogs do not always list every model.
    """
    headers = {"Authorization": f"Bearer {config.api_key}"} if config.api_key else {}
    try:
        with httpx.Client(timeout=PROBE_TIMEOUT_SECONDS, transport=transport) as client:
            response = client.get(_models_url(config), headers=headers)
    except httpx.HTTPError as exc:
        return ProbeResult(
            reachable=False,
            message=f"Could not reach {config.base_url}: {exc.__class__.__name__}. "
            "Check the address and that the server is running.",
        )

    if response.status_code in (401, 403):
        return ProbeResult(
            reachable=False,
            message="The endpoint rejected the API key (HTTP "
            f"{response.status_code}). Check the key.",
        )
    if response.status_code == 404:
        return ProbeResult(
            reachable=False,
            message="The endpoint answered 404 for the model list. "
            "OpenAI-compatible URLs usually end in /v1.",
        )
    if response.status_code >= 400:
        return ProbeResult(
            reachable=False,
            message=f"The endpoint answered HTTP {response.status_code}.",
        )

    try:
        payload = response.json()
    except ValueError:
        payload = None
    listed = _listed_model_names(config, payload) - {""}
    names = sorted(listed)
    if not listed:
        return ProbeResult(
            reachable=True,
            model_listed=None,
            message="Connected. The server did not list models, so the model name is unchecked.",
        )
    if not check_model:
        return ProbeResult(reachable=True, message="Connected.", models=names)
    if config.agent_model in listed:
        return ProbeResult(
            reachable=True, model_listed=True, message="Connected. Model found.", models=names
        )
    return ProbeResult(
        reachable=True,
        model_listed=False,
        models=names,
        message=f"Connected, but model {config.agent_model!r} is not in the server's list. "
        "Check the spelling.",
    )


def _validate_base_url(raw: str) -> str:
    cleaned = raw.strip().rstrip("/")
    parts = urlsplit(cleaned)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise HTTPException(status_code=422, detail="Base URL must start with http:// or https://.")
    return cleaned


@router.get("/status", response_model=SetupStatus)
async def setup_status() -> SetupStatus:
    config = llm_config()
    source = config_source()
    return SetupStatus(
        configured=source != "none",
        source=source,
        persistent=setup_file_path() is not None,
        provider=config.provider,
        base_url=config.base_url,
        agent_model=config.agent_model,
        api_key_set=bool(config.api_key),
    )


class ModelList(BaseModel):
    models: list[str]
    default: str | None = None
    """The configured model, used when the user has not picked one in the composer."""
    message: str | None = None


@router.get("/models", response_model=ModelList)
async def list_models() -> ModelList:
    """Model names the configured server reports, for the composer's model picker."""
    config = llm_config()
    headers = {"Authorization": f"Bearer {config.api_key}"} if config.api_key else {}
    try:
        async with httpx.AsyncClient(timeout=PROBE_TIMEOUT_SECONDS) as client:
            response = await client.get(_models_url(config), headers=headers)
        response.raise_for_status()
        names = sorted(_listed_model_names(config, response.json()) - {""})
    except (httpx.HTTPError, ValueError) as exc:
        message = f"Could not read the model list: {exc.__class__.__name__}."
        return ModelList(models=[], default=config.agent_model, message=message)
    return ModelList(models=names, default=config.agent_model)


@router.post("/check", response_model=ProbeResult)
def check_setup(request: LLMCheckRequest) -> ProbeResult:
    """Probe settings before they are saved, so the setup window can offer the server's models.

    The saved key is only reused for the saved address: it is never sent to a new one from here.
    """
    try:
        provider = normalize_provider(request.provider)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    base_url = _validate_base_url(request.base_url)
    api_key = (request.api_key or "").strip() or None
    previous = saved_config()
    if api_key is None and previous is not None and previous.base_url == base_url:
        api_key = previous.api_key

    candidate = LLMConfig(provider=provider, base_url=base_url, api_key=api_key, agent_model="")
    return probe_llm_endpoint(candidate, check_model=False)


@router.post("/llm", response_model=LLMSetupResponse)
async def save_setup(request: LLMSetupRequest) -> LLMSetupResponse:
    try:
        provider = normalize_provider(request.provider)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    base_url = _validate_base_url(request.base_url)
    api_key = (request.api_key or "").strip() or None
    if api_key is None:
        previous = saved_config()
        if previous is not None and previous.base_url == base_url:
            api_key = previous.api_key

    if setup_file_path() is None:
        raise HTTPException(
            status_code=500,
            detail="SIMXAI_DATA_DIR is not set, so the settings cannot be saved.",
        )

    requested_model = request.agent_model.strip()
    previous_saved = saved_config()
    agent_model = (
        requested_model
        or (previous_saved.agent_model if previous_saved is not None else "")
        or llm_config().agent_model
    )
    candidate = LLMConfig(
        provider=provider,
        base_url=base_url,
        api_key=api_key,
        agent_model=agent_model,
    )
    check = probe_llm_endpoint(candidate, check_model=bool(requested_model))
    if not check.reachable and not request.skip_check:
        raise HTTPException(
            status_code=400,
            detail={"message": check.message, "check": check.model_dump()},
        )
    save_llm_config(candidate)
    return LLMSetupResponse(saved=True, check=check)


class Preferences(BaseModel):
    llm_vision: bool
    llm_context_window: int
    thinking_enabled: bool


class PreferencesUpdate(BaseModel):
    """Only the fields that are sent are saved."""

    llm_vision: bool | None = None
    llm_context_window: int | str | None = None
    thinking_enabled: bool | None = None


def _preferences() -> Preferences:
    return Preferences(
        llm_vision=llm_vision(),
        llm_context_window=context_window(),
        thinking_enabled=thinking_enabled(),
    )


@router.get("/preferences", response_model=Preferences)
def get_preferences() -> Preferences:
    return _preferences()


@router.post("/preferences", response_model=Preferences)
def save_preferences(request: PreferencesUpdate) -> Preferences:
    changes = request.model_dump(exclude_none=True)
    if "llm_context_window" in changes:
        try:
            tokens = int(parse_token_count(changes["llm_context_window"]))
        except (ValueError, OverflowError):
            tokens = 0
        if tokens < 1:
            raise HTTPException(
                status_code=422, detail="Context window must be a number such as 32000 or 256k."
            )
        changes["llm_context_window"] = tokens
    try:
        save_app_settings(changes)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return _preferences()


class Features(BaseModel):
    genui_enabled: bool
    genui_widgets_enabled: bool
    memory_enabled: bool
    subagents_enabled: bool
    mcp_enabled: bool | None = None
    rag_enabled: bool | None = None


class FeaturesUpdate(BaseModel):
    """Only the fields that are sent are saved."""

    genui_enabled: bool | None = None
    genui_widgets_enabled: bool | None = None
    memory_enabled: bool | None = None
    subagents_enabled: bool | None = None
    mcp_enabled: bool | None = None
    rag_enabled: bool | None = None


class McpServer(BaseModel):
    name: str
    transport: str


class FeatureStatus(Features):
    automatic_restart: bool
    mcp_servers: list[McpServer]
    rag_available: bool


def _features() -> FeatureStatus:
    return FeatureStatus(
        genui_enabled=genui_enabled(),
        genui_widgets_enabled=genui_widgets_enabled(),
        memory_enabled=memory_enabled(),
        subagents_enabled=subagents_enabled(),
        mcp_enabled=mcp_enabled(),
        mcp_servers=mcp_servers(),
        rag_enabled=rag_enabled(),
        rag_available=rag_available(),
        automatic_restart=bool(settings.simxai_agent_restart_cmd.strip()),
    )


class McpServerRequest(BaseModel):
    """A server reached by URL. A server that runs a command is added by editing the file."""

    name: str = Field(pattern=r"^[A-Za-z0-9_-]{1,32}$")
    url: str
    token: str = ""


async def _count_mcp_tools(name: str, server: dict) -> int:
    """Connect once, so a wrong address is reported before it is saved."""
    try:
        from src.mcp_client.plugin import list_mcp_tools

        tools = await list_mcp_tools({"mcpServers": {name: server}}, settings.mcp_connect_timeout_s)
    except ImportError as exc:
        raise HTTPException(
            status_code=501, detail="MCP support is not installed in this app."
        ) from exc
    except Exception as exc:  # noqa: BLE001 - every failure means "cannot use this server"
        logger.info("MCP server %s is not usable: %s", name, type(exc).__name__)
        raise HTTPException(
            status_code=422,
            detail="Could not connect to this MCP server. Check the address and the token.",
        ) from exc
    return len(tools)


@router.post("/mcp", response_model=FeatureStatus)
async def add_mcp(request: McpServerRequest) -> FeatureStatus:
    url = request.url.strip()
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise HTTPException(status_code=422, detail="URL must start with http:// or https://.")
    server: dict = {"url": url}
    if request.token.strip():
        server["headers"] = {"Authorization": f"Bearer {request.token.strip()}"}
    if not await _count_mcp_tools(request.name, server):
        raise HTTPException(status_code=422, detail="This MCP server offers no tools.")
    try:
        add_mcp_server(request.name, server)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (RuntimeError, OSError) as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    if mcp_enabled():
        await asyncio.to_thread(_restart_agent)
    return _features()


@router.delete("/mcp/{name}", response_model=FeatureStatus)
def delete_mcp(name: str) -> FeatureStatus:
    try:
        remove_mcp_server(name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="No such MCP server.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (RuntimeError, OSError) as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    if mcp_enabled():
        _restart_agent()
    return _features()


def _restart_agent() -> None:
    """Run the configured restart command. The agent reads the features only when it starts."""
    command = shlex.split(settings.simxai_agent_restart_cmd)
    if not command:
        return
    try:
        # The command comes from the deployment environment, never from a request.
        subprocess.run(command, check=True, capture_output=True, timeout=RESTART_TIMEOUT_SECONDS)  # noqa: S603
    except (OSError, subprocess.SubprocessError) as exc:
        logger.error("Restarting the agent failed: %s", exc)
        raise HTTPException(
            status_code=500,
            detail="Saved, but the agent could not be restarted. Restart the app to apply.",
        ) from exc


@router.get("/features", response_model=FeatureStatus)
def get_features() -> FeatureStatus:
    return _features()


@router.post("/features", response_model=FeatureStatus)
def save_features(request: FeaturesUpdate) -> FeatureStatus:
    if request.mcp_enabled and not settings.mcp_enabled and mcp_slack_conflict():
        raise HTTPException(
            status_code=422,
            detail="MCP servers that run a command cannot be used with the Slack gateway. "
            "Set SLACK_GATEWAY_ENABLED=false first.",
        )
    if request.rag_enabled and not rag_available():
        raise HTTPException(
            status_code=422,
            detail="Document search needs its database. Install with docker/compose.rag.yaml.",
        )
    try:
        save_app_settings(request.model_dump(exclude_none=True))
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    _restart_agent()
    return _features()


class Embedding(BaseModel):
    mode: str
    model: str
    base_url: str
    api_key_set: bool


class EmbeddingRequest(BaseModel):
    mode: Literal["llm", "custom", "none"]
    model: str = ""
    base_url: str = ""
    api_key: str = ""


def _embedding() -> Embedding:
    config = embedding_config()
    return Embedding(
        mode=config.mode,
        model=config.model,
        base_url=config.base_url,
        api_key_set=bool(config.api_key),
    )


def _probe_embedding(model: str, base_url: str, api_key: str | None, use_llm_key: bool) -> None:
    """Embed one word, so a wrong model or vector size is reported before it is saved."""
    try:
        from src.rag.plugins.embedding import embedding_client

        vector = embedding_client(model, base_url, api_key, use_llm_key).embed_query("test")
    except ImportError as exc:
        raise HTTPException(
            status_code=501, detail="Document search is not installed in this app."
        ) from exc
    except Exception as exc:  # noqa: BLE001 - every failure means "cannot use this model"
        logger.info("Embedding model %s is not usable: %s", model, type(exc).__name__)
        raise HTTPException(
            status_code=422,
            detail="Could not get an embedding. Check the address, the key and the model name.",
        ) from exc
    if len(vector) != settings.rag_embed_dim:
        raise HTTPException(
            status_code=422,
            detail=f"{model} gives {len(vector)} numbers per text, but the document store needs "
            f"{settings.rag_embed_dim}. Choose a model such as bge-m3.",
        )


def _check_store_accepts_model() -> None:
    """Raises ``HTTPException`` when the stored documents were indexed with another model."""
    from src.rag import service

    try:
        service.runtime()
    except service.RagUnavailable as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/embedding", response_model=Embedding)
def get_embedding() -> Embedding:
    return _embedding()


@router.post("/embedding", response_model=Embedding)
def save_embedding_settings(request: EmbeddingRequest) -> Embedding:
    value: dict = {"mode": request.mode}
    if request.mode != "none":
        value["model"] = request.model.strip()
        if not value["model"]:
            raise HTTPException(status_code=422, detail="Enter the embedding model's name.")
    if request.mode == "custom":
        value["base_url"] = _validate_base_url(request.base_url)
        previous = saved_embedding()
        key = request.api_key.strip()
        # A blank key keeps the saved one only for the same address.
        if not key and previous.get("base_url") == value["base_url"]:
            key = previous.get("api_key") or ""
        if key:
            value["api_key"] = key
    if request.mode != "none":
        _probe_embedding(
            value["model"],
            value.get("base_url", ""),
            value.get("api_key"),
            use_llm_key=request.mode == "llm",
        )
    previous = saved_embedding()
    try:
        save_embedding(value)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    if rag_enabled():
        try:
            _check_store_accepts_model()
        except HTTPException:
            save_embedding(previous)
            raise
        _restart_agent()
    return _embedding()
