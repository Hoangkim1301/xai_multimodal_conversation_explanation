import json
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    llm_provider: str = "ollama"
    llm_base_url: str = "http://localhost:11434"
    llm_api_key: str | None = None
    agent_model: str = "qwen-3.5-9b"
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
    # Document-RAG plugin switch. Off: src.rag is never imported (see agent/plugins.py).
    rag_enabled: bool = Field(default=False, validation_alias="RAG_ENABLED")
    # Postgres with pgvector for document RAG, e.g. postgresql://rag:<password>@host:5432/rag.
    rag_database_url: str = Field(default="", validation_alias="RAG_DATABASE_URL")
    # Embedding model and endpoint. The endpoint defaults to LLM_BASE_URL (see src/rag/service.py).
    rag_embed_model: str = Field(default="bge-m3", validation_alias="RAG_EMBED_MODEL")
    rag_embed_base_url: str = Field(default="", validation_alias="RAG_EMBED_BASE_URL")
    # Dimension of RAG_EMBED_MODEL. Recorded in the index profile; HNSW needs 2000 or fewer.
    rag_embed_dim: int = Field(default=1024, validation_alias="RAG_EMBED_DIM")
    rag_chunk_size: int = Field(default=1000, validation_alias="RAG_CHUNK_SIZE")
    rag_chunk_overlap: int = Field(default=150, validation_alias="RAG_CHUNK_OVERLAP")
    # Ingest-time switches. PDF parser: vlm (page images to a vision model), pdfplumber (text
    # layer) or text (no PDFs; .md and .txt are always read as text). Chunker: fixed (characters)
    # or structure (by heading). Each combination is recorded with the document; rechunk
    # re-applies RAG_CHUNKER to the stored markdown.
    rag_parser: Literal["vlm", "pdfplumber", "text"] = Field(
        default="vlm", validation_alias="RAG_PARSER"
    )
    rag_chunker: Literal["fixed", "structure"] = Field(
        default="structure", validation_alias="RAG_CHUNKER"
    )
    # Vision model for RAG_PARSER=vlm. Empty model: the agent model. Empty URL: LLM_BASE_URL.
    rag_parser_model: str = Field(default="", validation_alias="RAG_PARSER_MODEL")
    rag_parser_base_url: str = Field(default="", validation_alias="RAG_PARSER_BASE_URL")
    rag_parser_concurrency: int = Field(default=4, validation_alias="RAG_PARSER_CONCURRENCY")
    rag_parser_dpi: int = Field(default=110, validation_alias="RAG_PARSER_DPI")
    # Seconds per HTTP request to the VLM. A page takes 35-70 s on the endpoint; without a bound a
    # hung request blocked an ingest job for an hour.
    rag_parser_timeout_s: float = Field(
        default=120.0, gt=0, validation_alias="RAG_PARSER_TIMEOUT_S"
    )
    rag_top_k: int = Field(default=5, validation_alias="RAG_TOP_K")
    # Query-time retriever: dense (vectors), tsvector and bm25 (keyword, BM25 needs pg_textsearch),
    # or hybrid (dense and BM25 fused by RRF). Without an embedder dense and hybrid run as bm25.
    rag_retriever: Literal["dense", "tsvector", "bm25", "hybrid"] = Field(
        default="hybrid", validation_alias="RAG_RETRIEVER"
    )
    # The k of reciprocal rank fusion: score = sum of 1 / (k + rank).
    rag_rrf_k: int = Field(default=60, ge=0, validation_alias="RAG_RRF_K")
    # Optional reranker over a larger candidate pool (core/rerank.py): none, endpoint (the
    # Cohere-style /rerank route) or llm (one chat call). Read per query into RagConfig.reranker.
    rag_reranker: Literal["none", "endpoint", "llm"] = Field(
        default="none", validation_alias="RAG_RERANKER"
    )
    # Endpoint: model (empty: qwen3-reranker-0.6b) and URL (empty: LLM_BASE_URL), same API key.
    # llm: chat model (empty: AGENT_MODEL) and URL (empty: LLM_BASE_URL).
    rag_reranker_model: str = Field(default="", validation_alias="RAG_RERANKER_MODEL")
    rag_reranker_base_url: str = Field(default="", validation_alias="RAG_RERANKER_BASE_URL")
    # Seconds before a reranker is skipped. Keep it well below RAG_TOOL_TIMEOUT_S.
    rag_reranker_timeout_s: float = Field(default=5.0, validation_alias="RAG_RERANKER_TIMEOUT_S")
    # Bounds on the search tool: seconds before it gives up, and tokens it may return.
    rag_tool_timeout_s: float = Field(default=10.0, validation_alias="RAG_TOOL_TIMEOUT_S")
    # Estimated tokens (one per four characters) of passages returned to the model per search.
    rag_tool_max_tokens: int = Field(default=1500, ge=1, validation_alias="RAG_TOOL_MAX_TOKENS")
    # Upload routes (src/rag/api.py): largest accepted file, and concurrent ingest jobs.
    rag_max_upload_mb: int = Field(default=50, validation_alias="RAG_MAX_UPLOAD_MB")
    rag_ingest_workers: int = Field(default=1, validation_alias="RAG_INGEST_WORKERS")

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
