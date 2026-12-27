from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.agent.tools import registry as agent_registry
from src.api.routes.health import router as health_router
from src.api.routes.instance import router as instance_router
from src.api.routes.models import router as models_router
from src.api.routes.setup import router as setup_router
from src.api.routes.title import router as title_router
from src.api.routes.upload import router as upload_router
from src.config.runtime_config import llm_config, rag_available, rag_enabled
from src.config.settings import settings


def _require_rag() -> None:
    if not rag_enabled():
        raise HTTPException(status_code=404, detail="Document search is switched off.")


def _mount_plugin_routes(app: FastAPI) -> None:
    """Mount the routes of every plugin the agent loaded. An off or unavailable plugin has none.

    With a document store configured, the RAG routes are mounted even while RAG is off: it is
    switched on in the Settings window, which restarts only the agent. They answer 404 until then.
    """
    for plugin in agent_registry.LOADED_PLUGINS:
        if plugin.routes is not None and plugin.name != "rag":
            app.include_router(plugin.routes)
    loaded = any(plugin.name == "rag" for plugin in agent_registry.LOADED_PLUGINS)
    if loaded or rag_available():
        from src.rag.api import router as rag_router

        app.include_router(rag_router, dependencies=[Depends(_require_rag)])


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: startup and shutdown."""
    # Startup — restore any models uploaded in previous sessions
    from src.models import loader

    upload_dir = Path(settings.upload_dir)
    restored = loader.restore_registry(upload_dir)
    print(
        f"Starting XAI Agent — LLM: {llm_config().agent_model} @ {llm_config().base_url}"
        f" | Restored {restored} model(s) from {upload_dir / 'registry.json'}"
    )
    yield
    # Shutdown
    print("Shutting down XAI Agent")


def create_app() -> FastAPI:
    """Factory function to create the FastAPI application."""
    app = FastAPI(
        title="XAI Conversational Agent",
        description="Multimodal Conversational XAI Agent API",
        version="0.1.0",
        lifespan=lifespan,
    )

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Routes
    app.include_router(health_router, tags=["health"])
    app.include_router(upload_router, tags=["upload"])
    app.include_router(models_router)
    app.include_router(instance_router, tags=["instance"])
    app.include_router(title_router, tags=["title"])
    app.include_router(setup_router)
    _mount_plugin_routes(app)
    # A web-only plugin: the agent does not load it, so it is mounted here.
    if settings.factory_enabled:
        from src.factory.api import router as factory_router

        app.include_router(factory_router)

    return app


app = create_app()
