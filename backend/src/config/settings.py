from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    llm_provider: str = "ollama"
    llm_base_url: str = "http://localhost:11434"
    llm_api_key: str | None = None
    agent_model: str = "llama3.1"
    cors_origins: list[str] = ["http://localhost:5173"]
    upload_dir: str = "../uploads"         # override with UPLOAD_DIR env var
    max_upload_size_mb: int = 100

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
    )


settings = Settings()
