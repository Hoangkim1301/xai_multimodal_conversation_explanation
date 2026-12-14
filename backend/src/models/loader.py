import json
import logging
import pickle
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.models.scan import load_joblib, load_pickle, scan_torch_archive

logger = logging.getLogger(__name__)

_REGISTRY_FILENAME = "registry.json"


@dataclass
class ModelRecord:
    model_id: str
    path: Path
    model: Any
    model_type: str
    framework: str
    modality: str
    n_classes: int | None
    classes: list[str] | None
    training_data_path: Path | None = None
    preprocessing: dict | None = None


_REGISTRY: dict[str, ModelRecord] = {}
_ACTIVE_MODEL_ID: str | None = None
_DISK_SYNC_ENABLED: bool = True


def load_model(path: Path) -> ModelRecord:
    """Deserialise a persisted model file and detect its type."""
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

    _REGISTRY[record.model_id] = record
    _ACTIVE_MODEL_ID = record.model_id
    if _DISK_SYNC_ENABLED:
        from src.config.settings import settings

        save_registry(Path(settings.upload_dir))


def get_active() -> ModelRecord | None:
    """Return the active model record."""
    global _ACTIVE_MODEL_ID

    upload_dir: Path | None = None
    if _DISK_SYNC_ENABLED:
        from src.config.settings import settings

        upload_dir = Path(settings.upload_dir)
        registry_path = upload_dir / _REGISTRY_FILENAME

        if registry_path.exists():
            try:
                data = json.loads(registry_path.read_text(encoding="utf-8"))
                disk_active_id = data.get("active_model_id")
                if disk_active_id:
                    if disk_active_id not in _REGISTRY:
                        restore_registry(upload_dir)
                    elif disk_active_id != _ACTIVE_MODEL_ID:
                        _ACTIVE_MODEL_ID = disk_active_id
            except (json.JSONDecodeError, OSError) as exc:
                logger.warning("Could not read registry.json in get_active: %s", exc)

    if _ACTIVE_MODEL_ID is None:
        return None

    active = _REGISTRY.get(_ACTIVE_MODEL_ID)
    if active is None:
        return None

    _ensure_known_image_preprocessing(active)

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
    records = list(_REGISTRY.values())
    for record in records:
        _ensure_known_image_preprocessing(record)
    return records


def get_by_id(model_id: str) -> ModelRecord | None:
    record = _REGISTRY.get(model_id)
    if record is not None:
        _ensure_known_image_preprocessing(record)
    return record


def set_training_data(model_id: str, path: Path) -> bool:
    record = _REGISTRY.get(model_id)
    if record is None:
        return False
    record.training_data_path = Path(path)
    if _DISK_SYNC_ENABLED:
        from src.config.settings import settings

        save_registry(Path(settings.upload_dir))
    return True


def set_active(model_id: str) -> bool:
    global _ACTIVE_MODEL_ID

    if model_id not in _REGISTRY:
        return False
    _ACTIVE_MODEL_ID = model_id
    if _DISK_SYNC_ENABLED:
        from src.config.settings import settings

        save_registry(Path(settings.upload_dir))
    return True


def delete_model(model_id: str) -> bool:
    """Remove a model from the registry and delete its file from disk."""
    global _ACTIVE_MODEL_ID

    record = _REGISTRY.pop(model_id, None)
    if record is None:
        return False

    from src.models import metadata as meta_module

    meta_module.remove(model_id)

    if model_id == _ACTIVE_MODEL_ID:
        _ACTIVE_MODEL_ID = next(iter(_REGISTRY), None)

    if _DISK_SYNC_ENABLED:
        from src.config.settings import settings

        save_registry(Path(settings.upload_dir))

    try:
        record.path.unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("Could not delete model file for %s: %s", model_id, exc)

    return True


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
            "training_data_path": (
                str(record.training_data_path) if record.training_data_path else None
            ),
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
    """Restore the registry from {upload_dir}/registry.json on startup."""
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
    registry_migrated = False
    for model_id, entry in data.get("models", {}).items():
        model_path = Path(entry["path"])
        if not model_path.exists():
            logger.warning(
                "Skipping model %s because the file does not exist at %s",
                model_id,
                model_path,
            )
            continue

        try:
            model = _deserialize_model(model_path)
        except Exception as exc:
            logger.warning("Skipping model %s because loading failed: %s", model_id, exc)
            continue

        tdp = entry.get("training_data_path")
        record = ModelRecord(
            model_id=entry["model_id"],
            path=model_path,
            model=model,
            model_type=entry.get("model_type", "unknown"),
            framework=entry.get("framework", "unknown"),
            modality=entry.get("modality", "unknown"),
            n_classes=entry.get("n_classes"),
            classes=entry.get("classes"),
            training_data_path=Path(tdp) if tdp else None,
            preprocessing=entry.get("preprocessing"),
        )
        # Older releases could register the first array inside a joblib pipeline.
        if entry.get("modality") == "unknown":
            modality = _detect_modality(model)
            if modality != "unknown":
                record.modality = modality
                if record.framework == "unknown":
                    record.framework = _detect_framework(model)
                if record.model_type == "unknown":
                    record.model_type = _detect_model_type(model)
                if not record.classes and (classes := _get_classes(model)) is not None:
                    record.classes = [str(label) for label in classes]
                    record.n_classes = len(classes)
                registry_migrated = True
        _REGISTRY[model_id] = record

        if "metadata" in entry:
            try:
                meta = ModelMetadata.model_validate(entry["metadata"])
                meta_module.store(model_id, meta)
            except Exception as exc:
                logger.warning("Could not restore metadata for model %s: %s", model_id, exc)

        before_preprocessing = record.preprocessing
        _ensure_known_image_preprocessing(record)
        if record.preprocessing != before_preprocessing:
            registry_migrated = True

        restored += 1

    active_id = data.get("active_model_id")
    if active_id and active_id in _REGISTRY:
        _ACTIVE_MODEL_ID = active_id
    elif _REGISTRY:
        _ACTIVE_MODEL_ID = next(iter(_REGISTRY))

    if registry_migrated:
        save_registry(upload_dir)

    return restored


def clear_registry() -> None:
    """Remove all in-memory state used by tests."""
    global _ACTIVE_MODEL_ID, _DISK_SYNC_ENABLED

    _REGISTRY.clear()
    _ACTIVE_MODEL_ID = None
    _DISK_SYNC_ENABLED = False


def _deserialize_model(path: Path) -> Any:
    """Load a persisted model from disk."""
    suffix = path.suffix.lower()
    if suffix == ".pt":
        import torch

        scan_torch_archive(path)
        try:
            model = torch.jit.load(str(path), map_location="cpu")
        except RuntimeError as exc:
            if "failed locating file constants.pkl" not in str(exc):
                raise
            raise ValueError(
                "SIMXAI requires a TorchScript .pt image model. The archive is missing "
                "constants.pkl, which is common with torch.save checkpoints. "
                "In your training environment, restore the trained model and export it "
                "with torch.jit.script(model.eval()).save('model_scripted.pt')."
            ) from exc
        model.eval()
        return model

    # Both loaders refuse denied globals (os, subprocess, eval, ...) before they can run.
    try:
        import joblib  # noqa: F401
    except ImportError:
        return load_pickle(path)

    # joblib also reads plain pickle files. pickle.load can stop at a nested
    # object array in a joblib stream and return it in place of the estimator.
    try:
        return load_joblib(path)
    except KeyError as exc:
        opcode = exc.args[0] if exc.args else None
        if not isinstance(opcode, int) or not 0 <= opcode <= 255:
            raise
        raise pickle.UnpicklingError(f"invalid load key, {chr(opcode)!r}.") from exc


def _detect_model_type(model: Any) -> str:
    try:
        from sklearn.base import is_classifier, is_regressor

        if is_classifier(model):
            return "classifier"
        if is_regressor(model):
            return "regressor"
    except ImportError:
        logger.debug("sklearn is not available; skipping sklearn model-type detection")
    except (AttributeError, TypeError, ValueError) as exc:
        logger.warning("sklearn type detection failed for model %s: %s", type(model).__name__, exc)

    torch_model_type = _detect_torch_model_type(model)
    if torch_model_type is not None:
        return torch_model_type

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
    try:
        import torch

        if isinstance(model, torch.nn.Module) and hasattr(model, "forward"):
            return "image"
    except ImportError:
        logger.debug("torch is not available; skipping PyTorch modality detection")

    if hasattr(model, "tokenizer"):
        return "text"
    try:
        from transformers import Pipeline

        if isinstance(model, Pipeline):
            return "text"
    except ImportError:
        logger.debug("transformers is not available; skipping HuggingFace modality detection")

    try:
        from sklearn.feature_extraction.text import (
            CountVectorizer,
            HashingVectorizer,
            TfidfVectorizer,
        )
        from sklearn.pipeline import Pipeline as SklearnPipeline

        text_vectorizers = (CountVectorizer, HashingVectorizer, TfidfVectorizer)
        if isinstance(model, SklearnPipeline) and any(
            isinstance(step, text_vectorizers) for _, step in model.steps
        ):
            return "text"
    except ImportError:
        pass

    if hasattr(model, "feature_importances_") or hasattr(model, "coef_"):
        return "tabular"
    try:
        from sklearn.base import is_classifier, is_regressor

        if is_classifier(model) or is_regressor(model):
            return "tabular"
    except ImportError:
        logger.debug("sklearn is not available; skipping sklearn modality detection")
    except Exception as exc:
        logger.warning(
            "sklearn modality detection failed for model %s: %s", type(model).__name__, exc
        )

    return "unknown"


def _get_classes(model: Any) -> list | None:
    return getattr(model, "classes_", None)


def apply_metadata_hints(record: ModelRecord, model_metadata: Any, source_name: str = "") -> None:
    """Fill gaps in a loaded record using user-provided metadata."""
    if model_metadata is None:
        return

    if record.model_type == "regressor" and model_metadata.dataset.target_classes:
        # A regressor has no class labels. Target values copied from the CSV would otherwise
        # become thousands of fake classes in the registry, the prompt and the tools.
        model_metadata.dataset.target_classes = []

    target_classes = [
        str(label) for label in model_metadata.dataset.target_classes if str(label).strip()
    ]
    if target_classes and not record.classes:
        record.classes = target_classes
        record.n_classes = len(target_classes)

    if record.model_type == "unknown" and target_classes:
        record.model_type = "classifier"

    explicit_preprocessing = getattr(model_metadata, "image_preprocessing", None)
    if explicit_preprocessing is not None:
        record.modality = "image"
        record.preprocessing = explicit_preprocessing.model_dump(mode="json")
    else:
        preprocessing = _infer_preprocessing(record.model, model_metadata, source_name)
        if preprocessing:
            record.preprocessing = preprocessing


def _ensure_known_image_preprocessing(record: ModelRecord) -> None:
    """Repair missing spatial metadata only for recognizable image bundles."""
    if record.modality != "image":
        return
    if isinstance(record.preprocessing, dict) and record.preprocessing.get("size"):
        return

    from src.models import metadata as meta_module

    model_metadata = meta_module.get(record.model_id)
    inferred = _infer_preprocessing(record.model, model_metadata, record.path.name)
    if inferred and inferred.get("size"):
        record.preprocessing = {**(record.preprocessing or {}), **inferred}


def get_classes(source: Any) -> list[Any]:
    """Return the model class values as a list."""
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


def _detect_torch_model_type(model: Any) -> str | None:
    try:
        import torch
    except ImportError:
        return None

    if not isinstance(model, torch.nn.Module):
        return None

    classes = _get_classes(model)
    if classes:
        return "classifier"

    for attr_name in ("num_classes", "n_classes", "output_classes"):
        value = getattr(model, attr_name, None)
        if isinstance(value, int):
            return "classifier" if value > 1 else "regressor"

    out_features = _last_linear_out_features(model)
    if out_features is None:
        return None
    return "classifier" if out_features > 1 else "regressor"


def _last_linear_out_features(model: Any) -> int | None:
    if not hasattr(model, "named_modules"):
        return None

    for _, module in reversed(list(model.named_modules())):
        out_features = getattr(module, "out_features", None)
        if isinstance(out_features, int):
            return out_features
    return None


def _first_conv_in_channels(model: Any) -> int | None:
    if not hasattr(model, "named_modules"):
        return None

    for _, module in model.named_modules():
        in_channels = getattr(module, "in_channels", None)
        if isinstance(in_channels, int):
            return in_channels
    return None


def _infer_preprocessing(model: Any, model_metadata: Any, source_name: str) -> dict | None:
    tags = " ".join(
        value
        for value in (
            source_name,
            getattr(model_metadata, "name", ""),
            getattr(model_metadata, "algorithm", ""),
            getattr(model_metadata, "description", ""),
            getattr(model_metadata, "training_notes", ""),
            getattr(getattr(model_metadata, "dataset", None), "name", ""),
            getattr(getattr(model_metadata, "dataset", None), "description", ""),
        )
        if value
    ).lower()

    preprocessing: dict[str, Any] = {}

    in_channels = _first_conv_in_channels(model)
    if in_channels == 1:
        preprocessing["color_mode"] = "grayscale"
    elif in_channels == 3:
        preprocessing["color_mode"] = "rgb"

    if "mnist" in tags:
        preprocessing.setdefault("color_mode", "grayscale")
        preprocessing["size"] = [28, 28]
        preprocessing["normalize_mean"] = [0.1307]
        preprocessing["normalize_std"] = [0.3081]

    if "cifar-10" in tags or "cifar10" in tags:
        preprocessing.setdefault("color_mode", "rgb")
        preprocessing["size"] = [32, 32]
        preprocessing["resize_mode"] = "letterbox"

    return preprocessing or None
