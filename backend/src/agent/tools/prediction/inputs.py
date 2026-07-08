"""Shared input preparation helpers for prediction-oriented tools."""

from src.models import metadata as meta_module


_LABEL_COLUMNS = {"target", "label", "labels", "class", "classes", "outcome", "y"}


def normalize_tabular_instance(instance: dict, record) -> dict:
    """Drop label-like columns and keep only the model's input features."""
    if not isinstance(instance, dict):
        return instance

    cleaned = {
        key: value
        for key, value in instance.items()
        if key.lower() not in _LABEL_COLUMNS
    }

    model_meta = meta_module.get(record.model_id)
    if model_meta and model_meta.dataset.feature_specs:
        feature_names = [f.name for f in model_meta.dataset.feature_specs]
        cleaned = {name: cleaned[name] for name in feature_names if name in cleaned}

    model_feature_count = getattr(record.model, "n_features_in_", None)
    if (
        isinstance(model_feature_count, int)
        and model_feature_count > 0
        and len(cleaned) > model_feature_count
    ):
        ordered_keys = list(cleaned.keys())[:model_feature_count]
        cleaned = {key: cleaned[key] for key in ordered_keys}

    return cleaned


def coerce_tabular_instance(instance: dict, record) -> dict:
    """Convert numeric-looking string values according to dataset metadata."""
    if not isinstance(instance, dict):
        return instance

    model_meta = meta_module.get(record.model_id)
    if not model_meta or not model_meta.dataset.feature_specs:
        return instance

    spec_map = {spec.name: spec for spec in model_meta.dataset.feature_specs}
    coerced = dict(instance)
    for feature_name, value in instance.items():
        spec = spec_map.get(feature_name)
        if spec is None or value is None or isinstance(value, (int, float)):
            continue
        if not isinstance(value, str):
            continue

        stripped = value.strip()
        if stripped == "":
            continue

        if spec.dtype == "float":
            try:
                coerced[feature_name] = float(stripped)
            except (TypeError, ValueError):
                pass
        elif spec.dtype == "int":
            try:
                coerced[feature_name] = int(float(stripped))
            except (TypeError, ValueError):
                pass

    return coerced
