from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.agent.tools import registry as agent_registry
from src.api.routes.health import router as health_router
from src.api.routes.instance import router as instance_router
from src.api.routes.models import router as models_router
from src.api.routes.setup import router as setup_router
from src.api.routes.title import router as title_router
from src.api.routes.upload import router as upload_router
from src.config.runtime_config import llm_config
from src.config.settings import settings


def _mount_plugin_routes(app: FastAPI) -> None:
    """Mount the routes of every plugin the agent loaded. An off or unavailable plugin has none."""
    for plugin in agent_registry.LOADED_PLUGINS:
        if plugin.routes is not None:
            app.include_router(plugin.routes)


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

    return app


app = create_app()
