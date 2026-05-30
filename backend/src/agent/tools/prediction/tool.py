"""Get prediction tool implementation."""

import pandas as pd
from langchain_core.tools import tool

from src.models import loader, metadata as meta_module


@tool
def get_prediction(instance: dict) -> dict:
    """Return the model's prediction for one data instance.

    Use this tool when the user asks what the model predicts for a specific
    set of feature values.

    Args:
        instance: A dict mapping feature names to their values.
                  Example: {"glucose": 148, "bmi": 33.6, "age": 50}

    Returns:
        A dict with keys:
          - predicted_label (str): The predicted class label.
          - confidence (float | None): Probability of the predicted class (0–1),
            or None if the model does not support predict_proba.
          - all_probabilities (dict[str, float] | None): Per-class probabilities
            if available, else None.
          - model_id (str): The ID of the model used.
    """
    record = loader.get_active()
    if record is None:
        return {"error": "No model loaded. Please upload a .pkl classifier first."}

    if record.model_type != "classifier":
        return {
            "error": f"Loaded model is a '{record.model_type}', not a classifier."
        }

    # Validate features against metadata if available
    model_meta = meta_module.get(record.model_id)
    if model_meta and model_meta.dataset.feature_specs:
        expected = {f.name for f in model_meta.dataset.feature_specs}
        provided = set(instance.keys())
        missing = expected - provided
        if missing:
            return {"error": f"Missing required features: {sorted(missing)}"}

    try:
        df = pd.DataFrame([instance])
        raw_prediction = record.model.predict(df)[0]

        label = (
            record.classes[int(raw_prediction)]
            if record.classes
            else str(raw_prediction)
        )

        all_proba = None
        confidence = None
        if hasattr(record.model, "predict_proba"):
            proba = record.model.predict_proba(df)[0]
            idx = int(raw_prediction) if record.classes else int(proba.argmax())
            confidence = float(proba[idx])
            all_proba = {
                (record.classes[i] if record.classes else str(i)): float(p)
                for i, p in enumerate(proba)
            }

        return {
            "predicted_label": label,
            "confidence": confidence,
            "all_probabilities": all_proba,
            "model_id": record.model_id,
        }
    except Exception as exc:
        return {"error": f"Prediction failed: {exc}"}


__all__ = ["get_prediction"]
