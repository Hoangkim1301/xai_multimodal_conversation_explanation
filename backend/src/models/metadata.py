from pydantic import BaseModel, Field


class FeatureSpec(BaseModel):
    name: str
    dtype: str                          # "float", "int", "category"
    description: str = ""
    min_value: float | None = None
    max_value: float | None = None
    feature_mean: float | None = None
    feature_std: float | None = None


class DatasetMetadata(BaseModel):
    name: str
    description: str = ""
    n_samples: int | None = None
    feature_specs: list[FeatureSpec] = Field(default_factory=list)
    target_classes: list[str] = Field(default_factory=list)
    target_description: str = ""


class ModelMetadata(BaseModel):
    name: str
    description: str = ""
    algorithm: str = ""                 # "RandomForest", "DecisionTree", …
    training_notes: str = ""
    dataset: DatasetMetadata


_METADATA_STORE: dict[str, ModelMetadata] = {}


def store(model_id: str, metadata: ModelMetadata) -> None:
    _METADATA_STORE[model_id] = metadata


def get(model_id: str) -> ModelMetadata | None:
    return _METADATA_STORE.get(model_id)


def get_all() -> dict[str, ModelMetadata]:
    return dict(_METADATA_STORE)


def remove(model_id: str) -> None:
    """Remove metadata for a single model — called on model deletion."""
    _METADATA_STORE.pop(model_id, None)


def clear() -> None:
    """Remove all metadata — used in tests."""
    _METADATA_STORE.clear()
