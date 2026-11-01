"""First-run setup: show and save the LLM connection used by the agent.

- ``GET  /setup/status`` says whether an LLM connection is configured. It never returns the API key.
- ``POST /setup/llm`` probes the endpoint and, when reachable, saves the settings to the data
  volume (``SIMXAI_DATA_DIR/config/llm.json``). A blank ``api_key`` keeps the saved key.

The app has no authentication (see AGENTS.md), so these routes are as open as the rest of the API.
"""

from urllib.parse import urlsplit

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.config.runtime_config import (
    LLMConfig,
    config_source,
    llm_config,
    normalize_provider,
    save_llm_config,
    saved_config,
    setup_file_path,
)

router = APIRouter(prefix="/setup", tags=["setup"])

PROBE_TIMEOUT_SECONDS = 10.0


class SetupStatus(BaseModel):
    configured: bool
    source: str
    persistent: bool
    provider: str | None = None
    base_url: str | None = None
    agent_model: str | None = None
    api_key_set: bool = False


class LLMSetupRequest(BaseModel):
    provider: str = Field(description="ollama or openai-compatible")
    base_url: str
    agent_model: str
    api_key: str | None = None
    skip_check: bool = False


class ProbeResult(BaseModel):
    reachable: bool
    model_listed: bool | None = None
    message: str


class LLMSetupResponse(BaseModel):
    saved: bool
    check: ProbeResult


def _models_url(config: LLMConfig) -> str:
    if config.is_openai_compatible:
        return f"{config.base_url}/models"
    return f"{config.base_url}/api/tags"


def _listed_model_names(config: LLMConfig, payload: object) -> set[str]:
    if not isinstance(payload, dict):
        return set()
    if config.is_openai_compatible:
        return {
            str(item.get("id", "")) for item in payload.get("data", []) if isinstance(item, dict)
        }
    names = set()
    for item in payload.get("models", []):
        if isinstance(item, dict):
            names.update(str(item.get(key, "")) for key in ("name", "model"))
    return names


def probe_llm_endpoint(
    config: LLMConfig, transport: httpx.BaseTransport | None = None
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
        hint = (
            "OpenAI-compatible URLs usually end in /v1."
            if config.is_openai_compatible
            else "Ollama URLs must not end in /v1."
        )
        return ProbeResult(
            reachable=False,
            message=f"The endpoint answered 404 for the model list. {hint}",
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
    listed = _listed_model_names(config, payload)
    if not listed:
        return ProbeResult(
            reachable=True,
            model_listed=None,
            message="Connected. The server did not list models, so the model name is unchecked.",
        )
    if config.agent_model in listed:
        return ProbeResult(reachable=True, model_listed=True, message="Connected. Model found.")
    return ProbeResult(
        reachable=True,
        model_listed=False,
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


@router.post("/llm", response_model=LLMSetupResponse)
async def save_setup(request: LLMSetupRequest) -> LLMSetupResponse:
    try:
        provider = normalize_provider(request.provider)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    agent_model = request.agent_model.strip()
    if not agent_model:
        raise HTTPException(status_code=422, detail="Model name is required.")

    base_url = _validate_base_url(request.base_url)
    api_key = (request.api_key or "").strip() or None
    if api_key is None:
        previous = saved_config()
        if previous is not None and previous.provider == provider:
            api_key = previous.api_key

    if provider == "openai-compatible" and not api_key:
        raise HTTPException(
            status_code=422,
            detail="An API key is required for the OpenAI-compatible provider.",
        )

    if setup_file_path() is None:
        raise HTTPException(
            status_code=500,
            detail="SIMXAI_DATA_DIR is not set, so the settings cannot be saved.",
        )

    candidate = LLMConfig(
        provider=provider,
        base_url=base_url,
        api_key=api_key,
        agent_model=agent_model,
    )
    check = probe_llm_endpoint(candidate)
    if not check.reachable and not request.skip_check:
        raise HTTPException(
            status_code=400,
            detail={"message": check.message, "check": check.model_dump()},
        )
    save_llm_config(candidate)
    return LLMSetupResponse(saved=True, check=check)
