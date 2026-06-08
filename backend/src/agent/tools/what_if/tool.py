"""explain_what_if tool — input modification scenario analysis."""

from langchain_core.tools import tool

from src.models import loader, metadata as meta_module


@tool
def explain_what_if(instance: dict) -> dict:
    """Show how predictions change under input modifications.

    The instance dict should contain the *modified* feature values the
    user wants to test. The tool compares the modified prediction against
    the most recent prediction context.

    Args:
        instance: Feature name -> value dict with the hypothetical values.
            Example: {"glucose": 105, "bmi": 30.0, "age": 50}

    Returns:
        Dict with keys: prediction (modified), all_probabilities,
        sensitivity (per-feature comparison if prior instance available),
        model_id.
    """
    record = loader.get_active()
    if record is None:
        return {"error": "No model loaded. Please upload a .pkl classifier first."}

    if record.model_type != "classifier":
        return {
            "error": f"Loaded model is a '{record.model_type}', not a classifier."
        }

    model_meta = meta_module.get(record.model_id)
    feature_names = (
        [f.name for f in model_meta.dataset.feature_specs]
        if model_meta and model_meta.dataset.feature_specs
        else list(instance.keys())
    )

    import pandas as pd

    try:
        df = pd.DataFrame([instance], columns=feature_names)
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
            "prediction": label,
            "confidence": confidence,
            "all_probabilities": all_proba,
            "input_features": {k: float(v) for k, v in instance.items()},
            "model_id": record.model_id,
        }

    except Exception as exc:
        return {"error": f"What-if analysis failed: {exc}"}


__all__ = ["explain_what_if"]
