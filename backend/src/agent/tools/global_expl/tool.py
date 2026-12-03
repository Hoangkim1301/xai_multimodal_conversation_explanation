"""get_global_explanation tool — modality-aware dispatch."""

from langchain_core.tools import tool
from src.agent.model_context import resolve_model
from src.models import metadata as meta_module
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
        explainer = ImageExplainer()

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
        return explainer.global_explain(record.model, samples)

    if record.modality == "text":
        explainer = TextExplainer()

        if record.training_data_path is None:
            return {
                "error": (
                    "Training data required for global text explanation. "
                    "Upload via POST /upload/training-data."
                )
            }

        try:
            import pandas as pd

            df = pd.read_csv(record.training_data_path)
            text_col = df.columns[0]
            training_data = df[text_col].tolist()
        except Exception as exc:
            return {"error": f"Failed to read training data CSV: {exc}"}

        return explainer.global_explain(record.model, training_data)

    # tabular / unknown
    if record.training_data_path is None:
        # Try feature_importances_ fallback
        if hasattr(record.model, "feature_importances_"):
            model_meta = meta_module.get(record.model_id)
            feature_names = (
                [f.name for f in model_meta.dataset.feature_specs]
                if model_meta and model_meta.dataset.feature_specs
                else None
            )
            explainer = TabularExplainer()
            return explainer._feature_importance_fallback(record.model, feature_names)
        return {
            "error": (
                "Training data required for global explanation. "
                "Upload via POST /upload/training-data."
            )
        }

    import pandas as pd

    model_meta = meta_module.get(record.model_id)
    feature_names = (
        [f.name for f in model_meta.dataset.feature_specs]
        if model_meta and model_meta.dataset.feature_specs
        else None
    )

    try:
        df = pd.read_csv(record.training_data_path)

        X = df[feature_names] if feature_names else df  # keep DataFrame, do NOT use .values
    except Exception as exc:
        return {"error": f"Failed to read training data CSV: {exc}"}

    explainer = TabularExplainer()
    return explainer.global_explain(record.model, X, feature_names=feature_names)


__all__ = ["get_global_explanation"]
