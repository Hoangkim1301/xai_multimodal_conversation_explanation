"""First-run setup: show and save the LLM connection used by the agent.

- ``GET/POST /setup/preferences`` read and save the model options (``config/app.json``).
- ``GET/POST /setup/features`` switch optional agent features; saving restarts the agent.
- ``GET  /setup/status`` says whether an LLM connection is configured. It never returns the API key.
- ``POST /setup/check`` probes unsaved settings and lists the server's models to choose from.
- ``POST /setup/llm`` probes the endpoint and, when reachable, saves the settings to the data
  volume (``SIMXAI_DATA_DIR/config/llm.json``). A blank ``api_key`` keeps the saved key only
  while the address is unchanged, so the key is never sent to another server.

The app has no authentication (see AGENTS.md), so these routes are as open as the rest of the API.
"""

import logging
import shlex
import subprocess
from urllib.parse import urlsplit

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.config.runtime_config import (
    LLMConfig,
    config_source,
    context_window,
    genui_enabled,
    genui_widgets_enabled,
    llm_config,
    llm_vision,
    memory_enabled,
    normalize_provider,
    save_app_settings,
    save_llm_config,
    saved_config,
    setup_file_path,
    subagents_enabled,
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


class PreferencesUpdate(BaseModel):
    """Only the fields that are sent are saved."""

    llm_vision: bool | None = None
    llm_context_window: int | str | None = None


def _preferences() -> Preferences:
    return Preferences(llm_vision=llm_vision(), llm_context_window=context_window())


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


class FeatureStatus(Features):
    automatic_restart: bool


def _features() -> FeatureStatus:
    return FeatureStatus(
        genui_enabled=genui_enabled(),
        genui_widgets_enabled=genui_widgets_enabled(),
        memory_enabled=memory_enabled(),
        subagents_enabled=subagents_enabled(),
        automatic_restart=bool(settings.simxai_agent_restart_cmd.strip()),
    )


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
def save_features(request: Features) -> FeatureStatus:
    try:
        save_app_settings(request.model_dump())
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    _restart_agent()
    return _features()
