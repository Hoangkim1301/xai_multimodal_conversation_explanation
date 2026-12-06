import json

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    llm_provider: str = "openai-compatible"
    llm_base_url: str = "http://localhost:8000/v1"
    llm_api_key: str | None = None
    agent_model: str = "qwen-3.5-9b"
    # Whether the chat LLM accepts images. Unset: send the image and retry without it if the
    # provider rejects it. False: never send it (text-only LLM). True: always send it.
    llm_vision: bool | None = Field(default=None, validation_alias="LLM_VISION")
    active_model_file: str | None = Field(default=None, validation_alias="ACTIVE_MODEL_FILE")
    cors_origins: list[str] = ["http://localhost:5173"]
    upload_dir: str = Field(default="../uploads", validation_alias="UPLOAD_DIR")
    max_upload_size_mb: int = Field(default=200, validation_alias="MAX_UPLOAD_SIZE_MB")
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
    vcece_variant: str = Field(default="v_cece_vlm", validation_alias="VCECE_VARIANT")
    vcece_vlm_model: str = Field(default="", validation_alias="VCECE_VLM_MODEL")
    vcece_webui_url: str = Field(default="", validation_alias="VCECE_WEBUI_URL")
    vcece_diffusion_model: str = Field(default="", validation_alias="VCECE_DIFFUSION_MODEL")
    vcece_grounding_dino_model: str = Field(
        default="IDEA-Research/grounding-dino-base",
        validation_alias="VCECE_GROUNDING_DINO_MODEL",
    )
    vcece_sam_model: str = Field(
        default="facebook/sam-vit-base",
        validation_alias="VCECE_SAM_MODEL",
    )
    vcece_device: str = Field(default="cpu", validation_alias="VCECE_DEVICE")
    vcece_local_files_only: bool = Field(default=False, validation_alias="VCECE_LOCAL_FILES_ONLY")
    vcece_reference_dataset_path: str = Field(
        default="", validation_alias="VCECE_REFERENCE_DATASET_PATH"
    )
    vcece_max_steps: int | None = Field(default=None, validation_alias="VCECE_MAX_STEPS")
    vcece_ordering: str = Field(default="global_local", validation_alias="VCECE_ORDERING")
    gefa_sample_num: int = Field(default=256, validation_alias="GEFA_SAMPLE_NUM")
    gefa_baseline: str = Field(default="blur", validation_alias="GEFA_BASELINE")
    ig_steps: int = Field(default=50, validation_alias="IG_STEPS")
    ig_baseline: str = Field(default="blur", validation_alias="IG_BASELINE")
    # Persistent data volume (standalone image). Holds the LLM setup file at config/llm.json.
    simxai_data_dir: str = Field(default="", validation_alias="SIMXAI_DATA_DIR")
    # Comma-separated tool names to leave out of the agent (see agent/tools/registry.py).
    disabled_tools: str = Field(default="", validation_alias="DISABLED_TOOLS")

    @property
    def effective_agent_model(self) -> str:
        """Served model name, following the model switcher when one is deployed.

        The cluster model controller writes the active model to ACTIVE_MODEL_FILE
        after each successful switch. Without the file, AGENT_MODEL is used.
        """
        if self.active_model_file:
            try:
                with open(self.active_model_file, encoding="utf-8") as handle:
                    served_name = json.load(handle).get("served_name")
                if isinstance(served_name, str) and served_name.strip():
                    return served_name.strip()
            except (OSError, ValueError, AttributeError):
                pass
        return self.agent_model

    @property
    def supports_thinking_toggle(self) -> bool:
        """The deployed Qwen thinking template accepts a per-request boolean."""
        model = self.effective_agent_model.strip().lower().rsplit("/", 1)[-1]
        provider = self.llm_provider.strip().lower().replace("_", "-")
        return provider in {"openai", "openai-compatible"} and model.startswith("qwen3.8-27b")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
