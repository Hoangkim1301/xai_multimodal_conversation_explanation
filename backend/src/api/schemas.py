from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """A single message in the conversation."""

    role: str  # "user" or "assistant"
    content: str


class ChatRequest(BaseModel):
    """Request body for the /chat endpoint."""

    message: str
    history: list[ChatMessage] = Field(default_factory=list)


class ChatResponse(BaseModel):
    """Response from the /chat endpoint."""

    response: str
    history: list[ChatMessage]


# ---------------------------------------------------------------------------
# Upload
# ---------------------------------------------------------------------------


class UploadResponse(BaseModel):
    model_id: str
    name: str                   # from ModelMetadata.name
    model_type: str             # "classifier" | "regressor" | "unknown"
    framework: str              # "sklearn" | "xgboost" | "lightgbm" | "unknown"
    n_classes: int | None
    classes: list[str] | None
    feature_names: list[str]


# ---------------------------------------------------------------------------
# Model list / activate
# ---------------------------------------------------------------------------


class ModelSummary(BaseModel):
    model_id: str
    name: str                   # from ModelMetadata.name, or fallback
    framework: str
    model_type: str
    n_classes: int | None
    classes: list[str] | None
    feature_names: list[str]
    is_active: bool


class ModelListResponse(BaseModel):
    active_model_id: str | None
    models: list[ModelSummary]


class ActivateResponse(BaseModel):
    model_id: str
    is_active: bool


class DeleteResponse(BaseModel):
    model_id: str
    deleted: bool


class RenameRequest(BaseModel):
    name: str


class RenameResponse(BaseModel):
    model_id: str
    name: str


class TrainingDataUploadResponse(BaseModel):
    model_id: str
    training_data_path: str
    n_samples: int
    feature_stats: dict[str, dict[str, float]]
