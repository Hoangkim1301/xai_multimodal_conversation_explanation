"""get_global_explanation tool — modality-aware dispatch."""

import pandas as pd
from langchain_core.tools import tool

from src.agent.model_context import resolve_model
from src.agent.tools._common import metadata_feature_names
from src.models.loader import ModelRecord
from src.xai.image import ImageExplainer
from src.xai.tabular import TabularExplainer
from src.xai.text import TextExplainer


@tool(parse_docstring=True)
def get_global_explanation(model_id: str | None = None) -> dict:
    """Provide a global explanation of overall model behavior.

    Use when the user asks what the model relies on overall (important features,
    tokens or image regions across the training data), not for one instance.
    Tabular models use SHAP global importance, text models use token importance
    over the corpus, image models use an average GEFA attribution heatmap.

    Tabular feature importances are mean absolute SHAP values: they show how strongly a
    feature matters on average, with no direction. They do not say whether a higher value
    raises or lowers the prediction.

    Args:
        model_id: model_id from the model catalog; omit when only one model exists.
    """
    record = resolve_model(model_id)
    if record is None:
        return {"error": "No model loaded. Please upload a .pkl classifier first."}

    if record.modality == "image":
        return _global_image(record)
    if record.modality == "text":
        return _global_text(record)
    return _global_tabular(record)


def _global_image(record: ModelRecord) -> dict:
    if record.training_data_path is None:
        return {
            "error": (
                "Training data required for global image explanation. "
                "Upload via POST /upload/training-data."
            )
        }
    try:
        from src.xai.image_training import load_image_training_data

        training_data = load_image_training_data(
            record.training_data_path,
            record.preprocessing or {},
            classes=record.classes,
        )
    except Exception as exc:
        return {"error": f"Failed to read training data CSV: {exc}"}

    samples = (
        training_data.inputs[index : index + 1] for index in range(training_data.sample_count)
    )
    return ImageExplainer().global_explain(record.model, samples)


def _global_text(record: ModelRecord) -> dict:
    if record.training_data_path is None:
        return {
            "error": (
                "Training data required for global text explanation. "
                "Upload via POST /upload/training-data."
            )
        }
    try:
        df = pd.read_csv(record.training_data_path)
        corpus = df[df.columns[0]].tolist()
    except Exception as exc:
        return {"error": f"Failed to read training data CSV: {exc}"}
    return TextExplainer().global_explain(record.model, corpus)


def _global_tabular(record: ModelRecord) -> dict:
    feature_names = metadata_feature_names(record)
    if record.training_data_path is None:
        if hasattr(record.model, "feature_importances_"):
            return TabularExplainer()._feature_importance_fallback(record.model, feature_names)
        return {
            "error": (
                "Training data required for global explanation. "
                "Upload via POST /upload/training-data."
            )
        }

    try:
        df = pd.read_csv(record.training_data_path)
        # Keep a DataFrame: pipelines that select columns by name fail on a bare ndarray.
        X = df[feature_names] if feature_names else df
    except Exception as exc:
        return {"error": f"Failed to read training data CSV: {exc}"}
    return TabularExplainer().global_explain(record.model, X, feature_names=feature_names)


__all__ = ["get_global_explanation"]
