import math
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

MODEL_CARD_MAX_BYTES = 1024 * 1024


class FeatureSpec(BaseModel):
    name: str
    dtype: str  # "float", "int", "category"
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


class ImagePreprocessingMetadata(BaseModel):
    """Model-specific preprocessing required before image inference."""

    size: tuple[int, int]
    color_mode: Literal["rgb", "grayscale"] = "rgb"
    resize_mode: Literal["letterbox"] = "letterbox"
    pad_value: float = Field(default=0.0, ge=0.0, le=1.0)
    normalize_mean: list[float] = Field(default_factory=list)
    normalize_std: list[float] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_contract(self) -> "ImagePreprocessingMetadata":
        height, width = self.size
        if height <= 0 or width <= 0:
            raise ValueError("image preprocessing size must contain positive dimensions")
        if height * width > 4096 * 4096:
            raise ValueError("image preprocessing target is too large")

        channels = 1 if self.color_mode == "grayscale" else 3
        if not math.isfinite(self.pad_value):
            raise ValueError("image preprocessing padding value must be finite")
        means = len(self.normalize_mean)
        stds = len(self.normalize_std)
        if means != stds or means not in (0, channels):
            raise ValueError(
                "normalization mean and std must both be empty or match the color channels"
            )
        if any(value <= 0 for value in self.normalize_std):
            raise ValueError("normalization standard deviations must be positive")
        if any(not math.isfinite(value) for value in self.normalize_mean):
            raise ValueError("normalization means must be finite")
        if any(not math.isfinite(value) for value in self.normalize_std):
            raise ValueError("normalization standard deviations must be finite")
        return self


class ModelMetadata(BaseModel):
    name: str
    description: str = ""
    algorithm: str = ""  # "RandomForest", "DecisionTree", …
    training_notes: str = ""
    model_card: str | None = None
    dataset: DatasetMetadata
    image_preprocessing: ImagePreprocessingMetadata | None = None

    @field_validator("model_card")
    @classmethod
    def validate_model_card(cls, card: str | None) -> str | None:
        if card is None:
            return None
        if len(card.encode("utf-8")) > MODEL_CARD_MAX_BYTES:
            raise ValueError("Model card exceeds 1 MiB")
        if not card.strip() or "\x00" in card:
            raise ValueError("Model card must contain Markdown text")
        lines = card.splitlines()
        if lines[0].rstrip() == "---":
            try:
                end = next(i for i in range(1, len(lines)) if lines[i].rstrip() == "---")
                fields = yaml.compose("\n".join(lines[1:end]), Loader=yaml.SafeLoader)
            except (StopIteration, yaml.YAMLError, RecursionError) as exc:
                raise ValueError("Invalid model card YAML front matter") from exc
            if fields is not None and not isinstance(fields, yaml.MappingNode):
                raise ValueError("Model card front matter must be a YAML mapping")
        return card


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
