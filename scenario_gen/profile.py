"""Model profiles: everything the pipeline needs to know about one uploaded model.

Read in-process from the backend model registry (the HTTP API cannot return features and
labels). Tabular classifiers only for now; other models raise ``UnsupportedModel``.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


class UnsupportedModel(Exception):
    """The model cannot be used by the generator (yet)."""


@dataclass
class ModelProfile:
    name: str
    model_id: str
    modality: str
    classes: list[str]
    features: list[dict[str, Any]]  # name, dtype
    pool: list[dict[str, Any]] = field(default_factory=list)  # instance rows, no target
    file_hash: str = ""

    @property
    def feature_names(self) -> list[str]:
        return [f["name"] for f in self.features]

    def excerpt(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "modality": self.modality,
            "classes": self.classes,
            "features": self.features,
        }


def _backend() -> None:
    os.environ.setdefault("UPLOAD_DIR", str(REPO_ROOT / "uploads"))
    backend = str(REPO_ROOT / "backend")
    if backend not in sys.path:
        sys.path.insert(0, backend)


def available_models() -> list[str]:
    _backend()
    from src.models import loader
    from src.models import metadata as meta

    loader.get_active()  # refreshes the disk-backed registry
    names = []
    for record in loader.get_all():
        m = meta.get(record.model_id)
        names.append(m.name if m and m.name else record.model_id)
    return sorted(names)


def load_profile(name: str, pool_size: int = 200) -> ModelProfile:
    import hashlib

    import pandas as pd

    _backend()
    from src.models import loader
    from src.models import metadata as meta

    loader.get_active()
    for record in loader.get_all():
        m = meta.get(record.model_id)
        if (m.name if m and m.name else record.model_id) != name:
            continue
        if record.modality != "tabular" or record.model_type != "classifier":
            raise UnsupportedModel(
                f"{name}: only tabular classifiers are supported "
                f"(got {record.modality} {record.model_type})"
            )
        if m is None or not m.dataset.feature_specs:
            raise UnsupportedModel(f"{name}: no feature metadata")
        if record.training_data_path is None or not Path(record.training_data_path).is_file():
            raise UnsupportedModel(f"{name}: no training data file for the instance pool")
        features = [{"name": f.name, "dtype": f.dtype} for f in m.dataset.feature_specs]
        df = pd.read_csv(record.training_data_path)
        names = [f["name"] for f in features]
        missing = [n for n in names if n not in df.columns]
        if missing:
            raise UnsupportedModel(f"{name}: training data lacks columns {missing}")
        df = df[names].dropna().head(pool_size)
        pool = [{k: _py(v) for k, v in row.items()} for row in df.to_dict("records")]
        digest = hashlib.sha256(Path(record.path).read_bytes()).hexdigest()[:16]
        return ModelProfile(
            name=name,
            model_id=record.model_id,
            modality="tabular",
            classes=[str(c) for c in (record.classes or [])],
            features=features,
            pool=pool,
            file_hash=digest,
        )
    raise UnsupportedModel(f"{name}: not found among uploaded models")


def _py(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else value
