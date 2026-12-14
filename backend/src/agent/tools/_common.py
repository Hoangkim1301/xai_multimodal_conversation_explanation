"""Helpers shared by the tool modules in this package."""

import pandas as pd

from src.models import metadata as meta_module
from src.models.loader import ModelRecord


def metadata_feature_names(record: ModelRecord) -> list[str] | None:
    """Return the feature names declared in the model's dataset metadata, or None."""
    model_meta = meta_module.get(record.model_id)
    if model_meta and model_meta.dataset.feature_specs:
        return [spec.name for spec in model_meta.dataset.feature_specs]
    return None


def load_training_frame(
    record: ModelRecord, feature_names: list[str] | None
) -> pd.DataFrame | None:
    """Read the uploaded training CSV, keeping only ``feature_names`` when given.

    Returns None when no training data was uploaded or the file cannot be read.
    """
    if not record.training_data_path:
        return None
    try:
        frame = pd.read_csv(record.training_data_path)
        return frame[feature_names] if feature_names else frame
    except Exception:
        return None
