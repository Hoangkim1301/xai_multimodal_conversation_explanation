from fastapi import APIRouter

from src.config.runtime_config import context_window, llm_config
from src.config.settings import settings

router = APIRouter()


@router.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "ok",
        "supports_thinking_toggle": settings.supports_thinking_toggle,
        "llm_name": llm_config().agent_model,
        "context_window": context_window(),
    }
