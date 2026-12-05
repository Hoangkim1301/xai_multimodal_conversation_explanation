"""Shared input preparation helpers for prediction-oriented tools."""

from contextlib import suppress

from src.models import metadata as meta_module

_LABEL_COLUMNS = {"target", "label", "labels", "class", "classes", "outcome", "y"}


def normalize_tabular_instance(instance: dict, record) -> dict:
    """Drop label-like columns and keep only the model's input features.

    Declared feature names (metadata or the model's ``feature_names_in_``) are never
    dropped as label columns. When neither is available the instance is not truncated:
    a numpy-fitted model then rejects the column-count mismatch instead of receiving
    columns shifted by insertion order.
    """
    if not isinstance(instance, dict):
        return instance

    model_meta = meta_module.get(record.model_id)
    metadata_names = (
        [spec.name for spec in model_meta.dataset.feature_specs]
        if model_meta and model_meta.dataset.feature_specs
        else []
    )
    model_names = _model_feature_names(record.model)
    declared = set(metadata_names) | set(model_names)

    cleaned = {
        key: value
        for key, value in instance.items()
        if key in declared or str(key).lower() not in _LABEL_COLUMNS
    }

    if metadata_names:
        cleaned = {name: cleaned[name] for name in metadata_names if name in cleaned}
    elif model_names:
        cleaned = {name: cleaned[name] for name in model_names if name in cleaned}

    return cleaned


def coerce_tabular_instance(instance: dict, record) -> dict:
    """Convert numeric-looking string values according to dataset metadata.

    Values that cannot be represented exactly (non-numeric, non-finite, or non-integral
    for int features) are left as the original string.
    """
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
            with suppress(TypeError, ValueError, OverflowError):
                coerced[feature_name] = float(stripped)
        elif spec.dtype == "int":
            with suppress(TypeError, ValueError, OverflowError):
                coerced[feature_name] = _parse_integral(stripped)

    return coerced


def _model_feature_names(model) -> list[str]:
    names = getattr(model, "feature_names_in_", None)
    if names is None:
        return []
    return [str(name) for name in names]


def _parse_integral(text: str) -> int:
    """Return ``text`` as an int, raising ValueError unless it denotes a whole number."""
    try:
        return int(text)
    except ValueError:
        number = float(text)
    if not number.is_integer():
        raise ValueError(f"{text!r} is not a whole number")
    return int(number)
