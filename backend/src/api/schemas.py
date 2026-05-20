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


class ModelUploadMetadata(BaseModel):
    """Metadata provided with a model upload."""

    model_name: str = Field(min_length=1, max_length=120)
    target_name: str = Field(min_length=1, max_length=120)


class ModelUploadResponse(BaseModel):
    """Response returned after a successful model upload."""

    model_id: str
    filename: str
    stored_path: str
    size_bytes: int
    model_type: str
    already_exists: bool
    metadata: ModelUploadMetadata
