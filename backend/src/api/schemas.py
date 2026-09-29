from typing import Any, Literal

from pydantic import BaseModel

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


class InspectionFieldResponse(BaseModel):
    value: Any | None = None
    source: str = "unavailable"
    confidence: Literal["high", "medium", "low", "unknown"] = "unknown"


class UploadInspectionResponse(BaseModel):
    filename: str
    model_type: str
    framework: str
    modality: str
    fields: dict[str, InspectionFieldResponse]


# ---------------------------------------------------------------------------
# Model list / activate
# ---------------------------------------------------------------------------


class ModelSummary(BaseModel):
    model_id: str
    name: str                   # from ModelMetadata.name, or fallback
    modality: str
    framework: str
    model_type: str
    n_classes: int | None
    classes: list[str] | None
    algorithm: str = ""
    description: str = ""
    training_notes: str = ""
    dataset_name: str = ""
    dataset_description: str = ""
    feature_names: list[str]
    feature_summary: str = ""
    routing_hints: list[str] = []
    image_preprocessing: dict | None = None


class ModelListResponse(BaseModel):
    models: list[ModelSummary]


class ActivateResponse(BaseModel):
    model_id: str
    is_active: bool


class DeleteResponse(BaseModel):
    model_id: str
    deleted: bool


class ModelKnowledgeListResponse(BaseModel):
    model_id: str
    documents: list[str]


class ModelKnowledgeUploadResponse(BaseModel):
    model_id: str
    filename: str
    uploaded: bool


class ModelKnowledgeDeleteResponse(BaseModel):
    model_id: str
    filename: str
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


# ---------------------------------------------------------------------------
# Instance upload
# ---------------------------------------------------------------------------


class InstanceUploadResponse(BaseModel):
    instance_id: str
    type: str
    original_name: str
    thread_id: str | None = None


class ThreadInstanceResponse(BaseModel):
    instance_id: str
    type: str
    original_name: str
    mime_type: str
    content_url: str


class ThreadInstanceDeleteResponse(BaseModel):
    deleted: bool
