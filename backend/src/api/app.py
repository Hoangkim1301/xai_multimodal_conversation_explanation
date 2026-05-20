from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.config.settings import settings
from src.api.routes.health import router as health_router
from src.api.routes.chat import router as chat_router
from src.api.routes.upload import router as upload_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: startup and shutdown."""
    # Startup
    print(f"Starting XAI Agent — LLM: {settings.agent_model} @ {settings.llm_base_url}")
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
    app.include_router(chat_router, tags=["chat"])
    app.include_router(upload_router, tags=["upload"])

    return app


app = create_app()
