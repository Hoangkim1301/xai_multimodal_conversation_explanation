import pickle
from pathlib import Path


def detect_model_type(model: object) -> str:
    """Detect a broad model type for uploaded estimators."""
    try:
        from sklearn.base import ClassifierMixin, RegressorMixin  # type: ignore
    except ImportError:  # pragma: no cover - fallback when sklearn is unavailable
        ClassifierMixin = None  # type: ignore[assignment]
        RegressorMixin = None  # type: ignore[assignment]

    if ClassifierMixin is not None and isinstance(model, ClassifierMixin):
        return "sklearn_classifier"

    if RegressorMixin is not None and isinstance(model, RegressorMixin):
        return "sklearn_regressor"

    if hasattr(model, "predict_proba") and hasattr(model, "classes_"):
        return "classifier"

    if hasattr(model, "predict"):
        return "estimator"

    return model.__class__.__name__.lower()


def load_pickle_model(path: str | Path) -> tuple[object, str]:
    """Deserialize a pickle artifact and return (model, detected_type)."""
    model_path = Path(path)
    with model_path.open("rb") as file_obj:
        model = pickle.load(file_obj)  # noqa: S301 - trusted path inside configured uploads dir
    return model, detect_model_type(model)
