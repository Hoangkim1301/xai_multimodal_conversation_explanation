import json
import logging
import pickle
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_REGISTRY_FILENAME = "registry.json"


@dataclass
class ModelRecord:
    model_id: str
    path: Path
    model: Any                          # the deserialized estimator
    model_type: str                     # "classifier", "regressor", "unknown"
    framework: str                      # "sklearn", "xgboost", "lightgbm", "torch", "tensorflow", "unknown"
    modality: str                       # "tabular", "image", "text", "unknown"
    n_classes: int | None
    classes: list[str] | None
    training_data_path: Path | None = None
    preprocessing: dict | None = None   # preprocessing pipeline config


_REGISTRY: dict[str, ModelRecord] = {}
_ACTIVE_MODEL_ID: str | None = None
# In production this is always True (clear_registry is never called).
# clear_registry() sets it to False so tests that explicitly wipe the
# in-memory state don't trigger disk-sync and pick up stale registry.json.
_DISK_SYNC_ENABLED: bool = True


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_model(path: Path) -> ModelRecord:
    """Deserialise a .pkl file and detect its type.

    Security note: pickle.load executes arbitrary Python.  Only load files
    you trust — document this limitation at the upload boundary.
    """
    model = _deserialize_model(path)

    classes = _get_classes(model)
    return ModelRecord(
        model_id=str(uuid.uuid4()),
        path=path.resolve(),
        model=model,
        model_type=_detect_model_type(model),
        framework=_detect_framework(model),
        modality=_detect_modality(model),
        n_classes=len(classes) if classes is not None else None,
        classes=[str(c) for c in classes] if classes is not None else None,
    )


def register(record: ModelRecord) -> None:
    """Add a record to the in-memory registry and persist to disk."""
    global _ACTIVE_MODEL_ID
    upload_dir: Path | None = None
    _REGISTRY[record.model_id] = record
    _ACTIVE_MODEL_ID = record.model_id
    if _DISK_SYNC_ENABLED:
        from src.config.settings import settings  # lazy — avoids circular at module load
        save_registry(Path(settings.upload_dir))


def get_active() -> ModelRecord | None:
    """Return the active model record.

    When _DISK_SYNC_ENABLED is True (always in production), reads registry.json
    before returning so models uploaded or activated via a different process
    (FastAPI) are visible here (LangGraph Server).

    _DISK_SYNC_ENABLED is set to False by clear_registry() to keep tests
    isolated from whatever lives in the real uploads/ directory.
    """
    global _ACTIVE_MODEL_ID

    if _DISK_SYNC_ENABLED:
        from src.config.settings import settings  # lazy — avoids circular at module load

        upload_dir = Path(settings.upload_dir)
        registry_path = upload_dir / _REGISTRY_FILENAME

        if registry_path.exists():
            try:
                data = json.loads(registry_path.read_text(encoding="utf-8"))
                disk_active_id = data.get("active_model_id")
                if disk_active_id:
                    if disk_active_id not in _REGISTRY:
                        # Model not in memory yet — restore the full registry from disk
                        restore_registry(upload_dir)
                    elif disk_active_id != _ACTIVE_MODEL_ID:
                        # Active model was switched by another process; update pointer
                        _ACTIVE_MODEL_ID = disk_active_id
            except (json.JSONDecodeError, OSError) as exc:
                logger.warning("Could not read registry.json in get_active: %s", exc)

    if _ACTIVE_MODEL_ID is None:
        return None

    active = _REGISTRY.get(_ACTIVE_MODEL_ID)
    if active is None:
        return None

    if _DISK_SYNC_ENABLED and upload_dir is not None:
        from src.models import metadata as meta_module

        if meta_module.get(active.model_id) is None:
            restore_registry(upload_dir)
            if _ACTIVE_MODEL_ID is None:
                return None
            active = _REGISTRY.get(_ACTIVE_MODEL_ID)
            if active is None:
                return None

    return active


def get_all() -> list[ModelRecord]:
    return list(_REGISTRY.values())


def get_by_id(model_id: str) -> ModelRecord | None:
    """Return a specific model record by ID, or None if unknown."""
    return _REGISTRY.get(model_id)


def set_training_data(model_id: str, path: Path) -> bool:
    """Associate training data path with a registered model.

    Returns True on success, False if model_id is unknown.
    """
    record = _REGISTRY.get(model_id)
    if record is None:
        return False
    record.training_data_path = Path(path)
    if _DISK_SYNC_ENABLED:
        from src.config.settings import settings  # lazy — avoids circular at module load
        save_registry(Path(settings.upload_dir))
    return True


def set_active(model_id: str) -> bool:
    """Switch the active model.  Returns False if model_id is unknown."""
    from src.config.settings import settings

    global _ACTIVE_MODEL_ID
    if model_id not in _REGISTRY:
        return False
    _ACTIVE_MODEL_ID = model_id
    if _DISK_SYNC_ENABLED:
        save_registry(Path(settings.upload_dir))
    return True


def delete_model(model_id: str) -> bool:
    """Remove a model from the registry and delete its .pkl file from disk.

    Returns True if found and deleted, False if model_id was unknown.
    If the deleted model was active, the next available model becomes active.
    """
    global _ACTIVE_MODEL_ID

    record = _REGISTRY.pop(model_id, None)
    if record is None:
        return False

    from src.models import metadata as meta_module
    meta_module.remove(model_id)

    if _ACTIVE_MODEL_ID == model_id:
        _ACTIVE_MODEL_ID = next(iter(_REGISTRY), None)

    if _DISK_SYNC_ENABLED:
        from src.config.settings import settings
        save_registry(Path(settings.upload_dir))

    try:
        record.path.unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("Could not delete .pkl for model %s: %s", model_id, exc)

    return True


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def save_registry(upload_dir: Path) -> None:
    """Write the current registry state to {upload_dir}/registry.json."""
    from src.models import metadata as meta_module

    upload_dir.mkdir(parents=True, exist_ok=True)
    registry_path = upload_dir / _REGISTRY_FILENAME

    models_data: dict[str, Any] = {}
    for model_id, record in _REGISTRY.items():
        entry: dict[str, Any] = {
            "model_id": record.model_id,
            "path": str(record.path),
            "model_type": record.model_type,
            "framework": record.framework,
            "modality": record.modality,
            "n_classes": record.n_classes,
            "classes": record.classes,
            "training_data_path": str(record.training_data_path) if record.training_data_path else None,
            "preprocessing": record.preprocessing,
        }
        meta = meta_module.get(model_id)
        if meta is not None:
            entry["metadata"] = meta.model_dump()
        models_data[model_id] = entry

    data = {
        "active_model_id": _ACTIVE_MODEL_ID,
        "models": models_data,
    }
    registry_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def restore_registry(upload_dir: Path) -> int:
    """Restore the registry from {upload_dir}/registry.json on startup.

    Returns the number of models successfully restored.
    Missing .pkl files are logged and skipped — startup never crashes.
    """
    from src.models import metadata as meta_module
    from src.models.metadata import ModelMetadata

    global _ACTIVE_MODEL_ID

    registry_path = upload_dir / _REGISTRY_FILENAME
    if not registry_path.exists():
        return 0

    try:
        data = json.loads(registry_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Could not read registry.json: %s", exc)
        return 0

    restored = 0
    for model_id, entry in data.get("models", {}).items():
        pkl_path = Path(entry["path"])
        if not pkl_path.exists():
            logger.warning(
                "Skipping model %s — .pkl not found at %s", model_id, pkl_path
            )
            continue

        try:
            model = _deserialize_model(pkl_path)
        except Exception as exc:
            logger.warning(
                "Skipping model %s — failed to load .pkl: %s", model_id, exc
            )
            continue

        tdp = entry.get("training_data_path")
        record = ModelRecord(
            model_id=entry["model_id"],
            path=pkl_path,
            model=model,
            model_type=entry.get("model_type", "unknown"),
            framework=entry.get("framework", "unknown"),
            modality=entry.get("modality", "unknown"),
            n_classes=entry.get("n_classes"),
            classes=entry.get("classes"),
            training_data_path=Path(tdp) if tdp else None,
            preprocessing=entry.get("preprocessing"),
        )
        _REGISTRY[model_id] = record

        if "metadata" in entry:
            try:
                meta = ModelMetadata.model_validate(entry["metadata"])
                meta_module.store(model_id, meta)
            except Exception as exc:
                logger.warning(
                    "Could not restore metadata for model %s: %s", model_id, exc
                )

        restored += 1

    active_id = data.get("active_model_id")
    if active_id and active_id in _REGISTRY:
        _ACTIVE_MODEL_ID = active_id
    elif _REGISTRY:
        _ACTIVE_MODEL_ID = next(iter(_REGISTRY))

    return restored


def clear_registry() -> None:
    """Remove all in-memory state — used in tests.

    Also disables disk-sync so subsequent get_active() calls don't
    re-populate the registry from the real uploads/ directory.
    """
    global _ACTIVE_MODEL_ID, _DISK_SYNC_ENABLED
    _REGISTRY.clear()
    _ACTIVE_MODEL_ID = None
    _DISK_SYNC_ENABLED = False


def _deserialize_model(path: Path) -> Any:
    """Load a persisted model from disk.

    Some historical `.pkl` uploads in this project were created with
    `joblib.dump(...)` even though the UI and API describe them as pickle
    files. `pickle.load(...)` fails on those artifacts with errors such as
    `STACK_GLOBAL requires str`, so we retry with `joblib.load(...)`.
    """
    try:
        with open(path, "rb") as f:
            return pickle.load(f)  # noqa: S301
    except pickle.UnpicklingError as pickle_exc:
        try:
            import joblib
        except ImportError:
            raise pickle_exc

        logger.info("pickle.load failed for %s; retrying with joblib.load", path)
        try:
            return joblib.load(path)
        except Exception:
            raise pickle_exc


# ---------------------------------------------------------------------------
# Type detection helpers
# ---------------------------------------------------------------------------


def _detect_model_type(model: Any) -> str:
    try:
        from sklearn.base import is_classifier, is_regressor

        if is_classifier(model):
            return "classifier"
        if is_regressor(model):
            return "regressor"
    except ImportError:
        pass
    return "unknown"


def _detect_framework(model: Any) -> str:
    module = type(model).__module__
    if module.startswith("sklearn"):
        return "sklearn"
    if module.startswith("xgboost"):
        return "xgboost"
    if module.startswith("lightgbm"):
        return "lightgbm"
    try:
        import torch
        if isinstance(model, torch.nn.Module):
            return "torch"
    except ImportError:
        pass
    if module.startswith("torch"):
        return "torch"
    if module.startswith("tensorflow") or module.startswith("keras"):
        return "tensorflow"
    if hasattr(model, "layers"):
        return "tensorflow"
    return "unknown"


def _detect_modality(model: Any) -> str:
    # Check for image modality: torch model with forward accepting 4D tensors
    try:
        import torch
        if isinstance(model, torch.nn.Module) and hasattr(model, "forward"):
            return "image"
    except ImportError:
        pass

    # Check for text modality: HF Pipeline or model with tokenizer
    if hasattr(model, "tokenizer"):
        return "text"
    try:
        from transformers import Pipeline
        if isinstance(model, Pipeline):
            return "text"
    except ImportError:
        pass

    # Check for tabular modality: sklearn-based models
    if hasattr(model, "feature_importances_") or hasattr(model, "coef_"):
        return "tabular"
    try:
        from sklearn.base import is_classifier, is_regressor
        if is_classifier(model) or is_regressor(model):
            return "tabular"
    except (ImportError, AttributeError):
        pass

    return "unknown"


def _get_classes(model: Any) -> list | None:
    return getattr(model, "classes_", None)


def get_classes(source: Any) -> list[Any]:
    """Return the model class values as a list.

    Prefers the fitted estimator's ``classes_`` when available and falls back
    to the persisted registry classes on ``ModelRecord`` objects.
    """
    model = getattr(source, "model", source)
    classes = getattr(model, "classes_", None)
    if classes is not None:
        return list(classes)

    record_classes = getattr(source, "classes", None)
    if record_classes is not None:
        return list(record_classes)

    return []


def prediction_class_index(source: Any, raw_prediction: Any) -> int:
    """Resolve the class index for a model prediction."""
    classes = get_classes(source)
    if not classes:
        try:
            return int(raw_prediction)
        except (TypeError, ValueError):
            return 0

    if raw_prediction in classes:
        return classes.index(raw_prediction)

    if isinstance(raw_prediction, str):
        stripped = raw_prediction.strip()
        if stripped in classes:
            return classes.index(stripped)
        try:
            raw_prediction = int(float(stripped))
        except (TypeError, ValueError):
            return 0

    try:
        index = int(raw_prediction)
    except (TypeError, ValueError):
        return 0

    return index if 0 <= index < len(classes) else 0


def prediction_label(source: Any, raw_prediction: Any) -> str:
    """Convert a raw prediction into a display label string."""
    classes = get_classes(source)
    if raw_prediction in classes:
        return str(raw_prediction)

    index = prediction_class_index(source, raw_prediction)
    if 0 <= index < len(classes):
        return str(classes[index])

    return str(raw_prediction)


def probability_label(source: Any, index: int) -> str:
    """Return the label for a probability vector position."""
    classes = get_classes(source)
    if 0 <= index < len(classes):
        return str(classes[index])
    return str(index)
