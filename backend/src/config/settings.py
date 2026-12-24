import json
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Blank is a real choice here: an empty embedding model means keyword search only.
BLANK_IS_A_VALUE = {"rag_embed_model"}


def parse_token_count(value: object) -> object:
    """``256k`` or ``1.5m`` as a token count. Anything else is returned unchanged."""
    if isinstance(value, str):
        text = value.strip().lower().replace("_", "").replace(",", "")
        factor = {"k": 1_000, "m": 1_000_000}.get(text[-1:], 1)
        if factor > 1:
            return round(float(text[:-1]) * factor)
    return value


class Settings(BaseSettings):
    """Application settings loaded from environment variables.

    Each field is read from the environment variable of the same name in upper case.
    """

    llm_provider: str = "openai-compatible"
    # Command that restarts the agent server after a feature is switched in Settings. Empty: the
    # user restarts the app. The all-in-one image sets it (docker/standalone/supervisord.conf).
    simxai_agent_restart_cmd: str = ""
    # Folder of sample models that "Load sample models" registers (src/models/samples.py).
    simxai_samples_dir: str = ""
    llm_base_url: str = "http://localhost:8000/v1"
    llm_api_key: str | None = None
    agent_model: str = "qwen-3.5-9b"
    # Whether the chat LLM accepts images. Unset: send the image and retry without it if the
    # provider rejects it. False: never send it (text-only LLM). True: always send it.
    llm_vision: bool | None = None
    # Context window of the chat model in tokens, for the usage ring in the composer. The server
    # does not tell us, so it is set here: 256000 or 256k.
    llm_context_window: int = Field(default=256_000, ge=1)
    active_model_file: str | None = None
    cors_origins: list[str] = ["http://localhost:5173"]
    # Uploaded models and instances. Unset: uploads/ in SIMXAI_DATA_DIR (~/.simxai).
    upload_dir: str = ""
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
    # Where the Settings window saves (simxai.json). Default: ~/.simxai.
    # Containers set it to a volume that the API and the agent share.
    simxai_data_dir: str = Field(default_factory=lambda: str(Path.home() / ".simxai"))
    # Comma-separated tool names to leave out of the agent (see agent/tools/registry.py).
    disabled_tools: str = ""
    # Coding plugin switch (bash tool). Off: src.coding is never imported. It runs commands on
    # this machine, so keep it off unless every user is trusted (scripts/start-system.ps1 refuses
    # to start it together with the Slack gateway).
    coding_enabled: bool = False
    # Folder that holds one working subfolder per chat thread. Required when coding is on.
    coding_workspace: str = ""
    # Path of the bash executable. Empty: /bin/bash on Linux, Git Bash on Windows.
    coding_shell: str = ""
    # Seconds one bash call may run before its process tree is killed.
    coding_command_timeout_s: float = Field(default=30.0, gt=0)
    # Model calls allowed in one coding turn (MAX_MODEL_CALLS applies when coding is off).
    coding_max_model_calls: int = Field(default=100, ge=1)
    # MCP client plugin switch (docs/adr/0012). Off: src.mcp_client is never imported.
    mcp_enabled: bool = False
    # Absolute path of a JSON file in the {"mcpServers": {...}} format (see mcp.example.json).
    # Unset: mcp.json in SIMXAI_DATA_DIR (~/.simxai).
    mcp_config: str = ""
    # Agent-visible tool names (comma separated) that pause for the user's approval before running.
    mcp_approve: str = ""
    # Seconds the startup check may take to connect to the servers and list their tools.
    mcp_connect_timeout_s: float = Field(default=15.0, gt=0)
    # Guard layers for the ablation study, comma separated (for example "L1,L2"). Empty: none, and
    # src.guards is never imported (see agent/nodes.py).
    guard_layers: str = ""
    # Generative UI switch (render_spec tool). Off: the tool is left out (docs/adr/0009, 0011).
    genui_enabled: bool = False
    # Widget tools (build_widget, edit_widget): model-written HTML in a sandbox frame (ADR 0010).
    genui_widgets_enabled: bool = False
    # Memory plugin switch (memory tool, docs/adr/0014). Off: src.memory is never imported.
    memory_enabled: bool = False
    # Absolute folder for memory files. Required when memory is on.
    memory_dir: str = ""
    # global: one memory shared by all chats (long-term). thread: one folder per chat thread.
    memory_scope: str = "global"
    # Longest text one write may carry (characters) and longest view result before it is cut.
    memory_max_file_chars: int = Field(default=20000, ge=1)
    memory_max_view_chars: int = Field(default=16000, ge=1)
    # Agent skills (docs/adr/0011). Extra skill roots, absolute paths separated by ; or , (for
    # example ~/.agents/skills). Empty: only the skills shipped in src/agent/skills.
    skills_dirs: str = ""
    # Comma-separated skill names to offer. Empty: every skill found.
    skills_allow: str = ""
    # Longest skill body (characters) that is loaded; a longer skill is skipped.
    skills_max_chars: int = Field(default=40000, ge=1)
    # Subagents plugin switch (task and task_status tools, docs/adr/0015). Off: src.subagents is
    # never imported.
    subagents_enabled: bool = False
    # Seconds a foreground subagent may run before it is stopped.
    subagents_timeout_s: float = Field(default=600.0, gt=0)
    # LangGraph server URL for background subagent runs. Empty: the in-process server (or the SDK
    # default http://localhost:8123 outside the server).
    langgraph_url: str = ""
    # Hardening middleware (docs/adr/0013). Retry counts: 0 turns that retry off.
    harden_model_retries: int = Field(default=2, ge=0)
    harden_tool_retries: int = Field(default=2, ge=0)
    # Tool calls allowed in one agent run before the rest are refused. 0: no limit.
    harden_tool_call_limit: int = Field(default=25, ge=0)
    # Summarize older messages once the history reaches this many tokens (off by default).
    harden_summarize: bool = False
    harden_summarize_tokens: int = Field(default=60000, ge=1)
    # Newest messages kept verbatim when summarizing.
    harden_summarize_keep: int = Field(default=20, ge=1)
    # Document-RAG plugin switch. Off: src.rag is never imported (see agent/plugins.py).
    rag_enabled: bool = False
    # Postgres with pgvector for document RAG, e.g. postgresql://rag:<password>@host:5432/rag.
    rag_database_url: str = ""
    # Embedding model and endpoint. The endpoint defaults to LLM_BASE_URL (see src/rag/service.py).
    rag_embed_model: str = "bge-m3"
    rag_embed_base_url: str = ""
    # Dimension of RAG_EMBED_MODEL. Recorded in the index profile; HNSW needs 2000 or fewer.
    rag_embed_dim: int = 1024
    rag_chunk_size: int = 1000
    rag_chunk_overlap: int = 150
    # Ingest-time switches. PDF parser: vlm (page images to a vision model), pdfplumber (text
    # layer) or text (no PDFs; .md and .txt are always read as text). Chunker: fixed (characters)
    # or structure (by heading). Each combination is recorded with the document; rechunk
    # re-applies RAG_CHUNKER to the stored markdown.
    rag_parser: Literal["vlm", "pdfplumber", "text"] = "vlm"
    rag_chunker: Literal["fixed", "structure", "contextual"] = "structure"
    # Vision model for RAG_PARSER=vlm. Empty model: the agent model. Empty URL: LLM_BASE_URL.
    rag_parser_model: str = ""
    rag_parser_base_url: str = ""
    rag_parser_concurrency: int = 4
    rag_parser_dpi: int = 110
    # Seconds per HTTP request to the VLM. A page takes 35-70 s on the endpoint; without a bound a
    # hung request blocked an ingest job for an hour.
    rag_parser_timeout_s: float = Field(default=120.0, gt=0)
    # Contextual chunker (RAG_CHUNKER=contextual): one LLM call per chunk writes a short note that
    # places the chunk in its document. Empty model: the agent model. Empty URL: LLM_BASE_URL.
    rag_context_model: str = ""
    rag_context_base_url: str = ""
    rag_context_concurrency: int = 4
    rag_context_timeout_s: float = Field(default=120.0, gt=0)
    rag_top_k: int = 5
    # Query-time retriever: dense (vectors), tsvector and bm25 (keyword, BM25 needs pg_textsearch),
    # or hybrid (dense and BM25 fused by RRF). Without an embedder dense and hybrid run as bm25.
    rag_retriever: Literal["dense", "tsvector", "bm25", "hybrid"] = "hybrid"
    # The k of reciprocal rank fusion: score = sum of 1 / (k + rank).
    rag_rrf_k: int = Field(default=60, ge=0)
    # Optional reranker over a larger candidate pool (core/rerank.py): none, endpoint (the
    # Cohere-style /rerank route) or llm (one chat call). Read per query into RagConfig.reranker.
    rag_reranker: Literal["none", "endpoint", "llm"] = "none"
    # Endpoint: model (empty: qwen3-reranker-0.6b) and URL (empty: LLM_BASE_URL), same API key.
    # llm: chat model (empty: AGENT_MODEL) and URL (empty: LLM_BASE_URL).
    rag_reranker_model: str = ""
    rag_reranker_base_url: str = ""
    # Seconds before a reranker is skipped. Keep it well below RAG_TOOL_TIMEOUT_S.
    rag_reranker_timeout_s: float = 5.0
    # Bounds on the search tool: seconds before it gives up, and tokens it may return.
    rag_tool_timeout_s: float = 10.0
    # Estimated tokens (one per four characters) of passages returned to the model per search.
    rag_tool_max_tokens: int = Field(default=1500, ge=1)
    # Upload routes (src/rag/api.py): largest accepted file, and concurrent ingest jobs.
    rag_max_upload_mb: int = 50
    rag_ingest_workers: int = 1
    # Pooled Postgres connections per process (FastAPI and LangGraph each keep their own pool).
    rag_db_pool_size: int = Field(default=5, ge=1)
    rag_db_max_overflow: int = Field(default=5, ge=0)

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

    @field_validator("llm_context_window", mode="before")
    @classmethod
    def _context_window_with_k(cls, value: object) -> object:
        """Accept ``256k`` (and ``1.5m``) next to a plain token count."""
        return parse_token_count(value)

    @model_validator(mode="after")
    def _paths_in_data_dir(self) -> "Settings":
        data_dir = self.simxai_data_dir.strip()
        if not self.mcp_config.strip() and data_dir:
            self.mcp_config = str(Path(data_dir) / "mcp.json")
        if not self.upload_dir.strip():
            self.upload_dir = str(Path(data_dir or Path.home() / ".simxai") / "uploads")
        return self

    @model_validator(mode="before")
    @classmethod
    def _blank_uses_default(cls, data: object) -> object:
        """A blank ``KEY=`` means "not set": the default applies, not a parse error."""
        if isinstance(data, dict):
            for name in cls.model_fields:
                if data.get(name) == "" and name not in BLANK_IS_A_VALUE:
                    del data[name]
        return data

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
