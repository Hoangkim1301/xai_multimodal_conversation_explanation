from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    llm_provider: str = "ollama"
    llm_base_url: str = "http://localhost:11434"
    llm_api_key: str | None = None
    agent_model: str = "gemma4:31b-cloud"
    llm_supports_vision: bool = Field(
        default=False,
        validation_alias="LLM_SUPPORTS_VISION",
    )
    cors_origins: list[str] = ["http://localhost:5173"]
    upload_dir: str = Field(default="../uploads",
                            validation_alias="UPLOAD_DIR")
    max_upload_size_mb: int = Field(
        default=400, validation_alias="MAX_UPLOAD_SIZE_MB")
    instance_upload_dir: str = Field(
        default="uploads/instances", validation_alias="INSTANCE_UPLOAD_DIR")
    max_instance_mb: int = Field(
        default=10, validation_alias="MAX_INSTANCE_MB")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
