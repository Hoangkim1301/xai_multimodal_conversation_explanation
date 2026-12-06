import json

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables.

    Each field is read from the environment variable of the same name in upper case.
    """

    llm_provider: str = "openai-compatible"
    llm_base_url: str = "http://localhost:8000/v1"
    llm_api_key: str | None = None
    agent_model: str = "qwen-3.5-9b"
    # Whether the chat LLM accepts images. Unset: send the image and retry without it if the
    # provider rejects it. False: never send it (text-only LLM). True: always send it.
    llm_vision: bool | None = None
    active_model_file: str | None = None
    cors_origins: list[str] = ["http://localhost:5173"]
    upload_dir: str = "../uploads"
    max_upload_size_mb: int = 200
    max_instance_mb: int = 10
    max_image_pixels: int = 16_777_216
    polyjuice_model_path: str = "uw-hai/polyjuice"
    polyjuice_device: str = "cpu"
    polyjuice_local_files_only: bool = False
    text_ner_model: str = "en_core_web_sm"
    vcece_variant: str = "v_cece_vlm"
    vcece_vlm_model: str = ""
    vcece_webui_url: str = ""
    vcece_diffusion_model: str = ""
    vcece_grounding_dino_model: str = "IDEA-Research/grounding-dino-base"
    vcece_sam_model: str = "facebook/sam-vit-base"
    vcece_device: str = "cpu"
    vcece_local_files_only: bool = False
    vcece_reference_dataset_path: str = ""
    vcece_max_steps: int | None = None
    vcece_ordering: str = "global_local"
    gefa_sample_num: int = 256
    gefa_baseline: str = "blur"
    ig_steps: int = 50
    ig_baseline: str = "blur"
    # Persistent data volume (standalone image). Holds the LLM setup file at config/llm.json.
    simxai_data_dir: str = ""
    # Comma-separated tool names to leave out of the agent (see agent/tools/registry.py).
    disabled_tools: str = ""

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
