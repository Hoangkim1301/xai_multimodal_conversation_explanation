"""Sample models that ship with the standalone image, registered on request.

``SIMXAI_SAMPLES_DIR`` holds one folder per sample with ``model.pkl``, ``training.csv`` and
``card.json``, as the benchmark training scripts write them. Without it there are no samples.
"""

import json
import shutil
from pathlib import Path

import pandas as pd

from src.config.settings import settings
from src.models import loader
from src.models import metadata as meta_module
from src.models.metadata import ModelMetadata

_FILES = ("model.pkl", "training.csv", "card.json")


def _sample_dirs() -> list[Path]:
    if not settings.simxai_samples_dir:
        return []
    root = Path(settings.simxai_samples_dir)
    if not root.is_dir():
        return []
    return sorted(
        path for path in root.iterdir() if all((path / name).is_file() for name in _FILES)
    )


def _upload_name(sample: Path) -> str:
    return f"sample-{sample.name}.pkl"


def _is_loaded(sample: Path) -> bool:
    # By file name, which a rename in the UI does not change.
    return any(record.path.name == _upload_name(sample) for record in loader.get_all())


def list_samples() -> list[dict]:
    """Every shipped sample and whether it is in the model list."""
    return [{"id": sample.name, "loaded": _is_loaded(sample)} for sample in _sample_dirs()]


def _metadata(name: str, card: dict, training: pd.DataFrame) -> ModelMetadata:
    features = []
    for column_name, kind in card.get("feature_types", {}).items():
        spec = {"name": column_name, "dtype": "float" if kind == "numeric" else "category"}
        if kind == "numeric":
            column = training[column_name]
            spec.update(
                min_value=round(float(column.min()), 4),
                max_value=round(float(column.max()), 4),
                feature_mean=round(float(column.mean()), 4),
                feature_std=round(float(column.std()), 4),
            )
        features.append(spec)
    return ModelMetadata.model_validate(
        {
            "name": name,
            "algorithm": card["algorithm"],
            "description": card["description"],
            "training_notes": card["training_notes"],
            "dataset": {
                "name": card["dataset_name"],
                "description": f"Source: {card['dataset_url']} (license: {card['license']})",
                "n_samples": len(training),
                "feature_specs": features,
                "target_classes": card["class_labels"],
            },
        }
    )


def load_samples() -> list[str]:
    """Register the samples that are not loaded yet and return their model ids."""
    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    added = []
    for sample in _sample_dirs():
        if _is_loaded(sample):
            continue
        card = json.loads((sample / "card.json").read_text(encoding="utf-8"))
        model_metadata = _metadata(sample.name, card, pd.read_csv(sample / "training.csv"))

        model_path = upload_dir / _upload_name(sample)
        shutil.copyfile(sample / "model.pkl", model_path)
        record = loader.load_model(model_path)
        loader.apply_metadata_hints(record, model_metadata, source_name=model_path.name)
        meta_module.store(record.model_id, model_metadata)
        loader.register(record)

        training_path = upload_dir / f"{record.model_id}_training.csv"
        shutil.copyfile(sample / "training.csv", training_path)
        loader.set_training_data(record.model_id, training_path)
        added.append(record.model_id)
    return added
