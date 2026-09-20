"""get_model_performance tool — wraps xai.performance.compute_performance."""

from langchain_core.tools import tool

from src.agent.model_context import resolve_model
from src.models import loader, metadata as meta_module


@tool
def get_model_performance(metric: str = "all", model_id: str | None = None) -> dict:
    """Report a model performance metric.

    Computes accuracy, F1-macro, precision-macro, recall-macro, and optionally
    ROC-AUC using the uploaded training data.

    Args:
        metric: One of "accuracy", "f1", "precision", "recall", "roc_auc", "all".
            Defaults to "all".

    Returns:
        Dict with metric name -> float value keys, or error if no training data.
    """
    record = resolve_model(model_id)
    if record is None:
        return {"error": "No model loaded. Please upload a .pkl classifier first."}

    if record.training_data_path is None:
        return {
            "error": (
                "Training data not uploaded. "
                "Use POST /upload/training-data to enable performance metrics."
            )
        }

    if record.modality == "image":
        try:
            from src.xai.image_training import load_image_training_data
            from src.xai.performance import compute_performance_from_predictions

            training_data = load_image_training_data(
                record.training_data_path,
                record.preprocessing or {},
                classes=record.classes,
            )
            import torch

            was_training = record.model.training
            record.model.eval()
            try:
                with torch.no_grad():
                    output = record.model(training_data.inputs)
            finally:
                record.model.train(was_training)
            if isinstance(output, (tuple, list)):
                output = output[0]
            if not isinstance(output, torch.Tensor) or output.ndim != 2:
                return {"error": "Image classifier must return a 2-D logits tensor"}
            output_width = int(output.shape[1])
            if output_width < 2:
                return {"error": "Image classifier logits must contain at least two class columns"}
            expected_width = len(record.classes) if record.classes else record.n_classes
            if expected_width is not None and output_width != expected_width:
                return {
                    "error": (
                        "Image classifier logits class width does not match the declared "
                        f"class count ({output_width} vs {expected_width})"
                    )
                }
            predictions = torch.argmax(output, dim=1).cpu().numpy()
            probabilities = torch.softmax(output, dim=1).cpu().numpy()
            return compute_performance_from_predictions(
                training_data.labels,
                predictions,
                y_proba=probabilities,
                metric=metric,
                classes=record.classes,
            )
        except Exception as exc:
            return {"error": f"Image performance evaluation failed: {exc}"}

    import pandas as pd
    from src.xai.performance import compute_performance

    try:
        df = pd.read_csv(record.training_data_path)
    except Exception as exc:
        return {"error": f"Failed to read training data CSV: {exc}"}

    model_meta = meta_module.get(record.model_id)
    feature_names = (
        [f.name for f in model_meta.dataset.feature_specs]
        if model_meta and model_meta.dataset.feature_specs
        else None
    )

    # Determine X and y
    if feature_names:
        target_cols = [c for c in df.columns if c not in feature_names]
    else:
        target_cols = [df.columns[-1]]  # last column as target

    if record.modality == "text":
        text_col = feature_names[0] if feature_names else df.columns[0]
        X = df[text_col].astype(str).tolist()
    else:
        X = df[feature_names].values if feature_names else df.iloc[:, :-1].values
    y = df[target_cols[0]].values if target_cols else df.iloc[:, -1].values

    return compute_performance(record.model, X, y, metric=metric, classes=record.classes)


__all__ = ["get_model_performance"]
