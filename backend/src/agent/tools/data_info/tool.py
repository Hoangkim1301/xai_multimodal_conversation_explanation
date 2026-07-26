"""get_data_information tool — reads from ModelMetadata and ModelRecord."""

from langchain_core.tools import tool

from src.agent.model_context import resolve_model
from src.models import loader, metadata as meta_module


@tool
def get_data_information(model_id: str | None = None) -> dict:
    """Provide information about the training and evaluation data.

    Use when the user asks about the dataset: features, sample count,
    feature ranges, target classes.

    Returns:
        Dict with keys: dataset_name, description, n_samples,
        features (list of feature specs), target_classes,
        target_description, training_data_available.
    """
    record = resolve_model(model_id)
    if record is None:
        return {"error": "No model loaded. Please upload a .pkl classifier first."}

    model_meta = meta_module.get(record.model_id)
    if model_meta is None:
        return {"error": "No metadata available for this model."}

    ds = model_meta.dataset
    return {
        "dataset_name": ds.name,
        "description": ds.description,
        "n_samples": ds.n_samples,
        "features": [
            {
                "name": f.name,
                "dtype": f.dtype,
                "description": f.description,
                "min": f.min_value,
                "max": f.max_value,
                "mean": f.feature_mean,
                "std": f.feature_std,
            }
            for f in ds.feature_specs
        ],
        "target_classes": ds.target_classes,
        "target_description": ds.target_description,
        "training_data_available": record.training_data_path is not None,
    }


__all__ = ["get_data_information"]
