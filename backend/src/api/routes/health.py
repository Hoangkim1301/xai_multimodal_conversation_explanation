from fastapi import APIRouter

from src.config.settings import settings

router = APIRouter()


@router.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "ok",
        "supports_thinking_toggle": settings.supports_thinking_toggle,
        "llm_name": settings.effective_agent_model,
        "context_window": settings.llm_context_window,
    }
