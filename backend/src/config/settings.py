from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    llm_provider: str = "ollama"
    llm_base_url: str = "http://localhost:11434"
    llm_api_key: str | None = None
    agent_model: str = "qwen-3.5-9b"
    cors_origins: list[str] = ["http://localhost:5173"]
    upload_dir: str = Field(default="../uploads", validation_alias="UPLOAD_DIR")
    max_upload_size_mb: int = Field(default=200, validation_alias="MAX_UPLOAD_SIZE_MB")
    instance_upload_dir: str = Field(
        default="uploads/instances", validation_alias="INSTANCE_UPLOAD_DIR"
    )
    max_instance_mb: int = Field(default=10, validation_alias="MAX_INSTANCE_MB")
    max_image_pixels: int = Field(default=16_777_216, validation_alias="MAX_IMAGE_PIXELS")
    polyjuice_model_path: str = Field(
        default="uw-hai/polyjuice", validation_alias="POLYJUICE_MODEL_PATH"
    )
    polyjuice_device: str = Field(default="cpu", validation_alias="POLYJUICE_DEVICE")
    polyjuice_local_files_only: bool = Field(
        default=False, validation_alias="POLYJUICE_LOCAL_FILES_ONLY"
    )
    text_ner_model: str = Field(default="en_core_web_sm", validation_alias="TEXT_NER_MODEL")
    # Persistent data volume (standalone image). Holds the LLM setup file at config/llm.json.
    simxai_data_dir: str = Field(default="", validation_alias="SIMXAI_DATA_DIR")
    # Comma-separated tool names to leave out of the agent (see agent/tools/registry.py).
    disabled_tools: str = Field(default="", validation_alias="DISABLED_TOOLS")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
