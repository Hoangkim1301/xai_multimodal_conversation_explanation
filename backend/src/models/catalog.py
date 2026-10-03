from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.models import loader
from src.models import metadata as meta_module

_FEATURE_PREVIEW_LIMIT = 4
_TEXT_PREVIEW_LIMIT = 160


@dataclass
class ModelCatalogEntry:
    model_id: str
    name: str
    modality: str
    model_type: str
    framework: str
    n_classes: int | None
    classes: list[str]
    algorithm: str
    description: str
    training_notes: str
    dataset_name: str
    dataset_description: str
    feature_names: list[str]
    feature_summary: str
    routing_hints: list[str]
    image_preprocessing: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "name": self.name,
            "modality": self.modality,
            "model_type": self.model_type,
            "framework": self.framework,
            "n_classes": self.n_classes,
            "classes": list(self.classes),
            "algorithm": self.algorithm,
            "description": self.description,
            "training_notes": self.training_notes,
            "dataset_name": self.dataset_name,
            "dataset_description": self.dataset_description,
            "feature_names": list(self.feature_names),
            "feature_summary": self.feature_summary,
            "routing_hints": list(self.routing_hints),
            **(
                {"image_preprocessing": self.image_preprocessing}
                if self.image_preprocessing is not None
                else {}
            ),
        }


def build_model_catalog() -> list[dict[str, Any]]:
    # LangGraph runs in a separate process from FastAPI and does not execute
    # FastAPI's startup lifespan. Refresh the disk-backed registry before
    # reading the in-memory records so a cold LangGraph process can see models
    # uploaded by the API process on its first turn.
    loader.get_active()
    entries = [build_model_catalog_entry(record).to_dict() for record in loader.get_all()]
    return entries


def build_model_catalog_entry(record) -> ModelCatalogEntry:
    meta = meta_module.get(record.model_id)
    feature_specs = list(meta.dataset.feature_specs) if meta else []
    feature_names = [feature.name for feature in feature_specs]
    classes = [str(label) for label in (record.classes or [])]

    return ModelCatalogEntry(
        model_id=record.model_id,
        name=(meta.name if meta and meta.name else record.model_id),
        modality=record.modality,
        model_type=record.model_type,
        framework=record.framework,
        n_classes=record.n_classes,
        classes=classes,
        algorithm=_trim_text(meta.algorithm if meta else ""),
        description=_trim_text(meta.description if meta else ""),
        training_notes=_trim_text(meta.training_notes if meta else ""),
        dataset_name=_trim_text(meta.dataset.name if meta else ""),
        dataset_description=_trim_text(meta.dataset.description if meta else ""),
        feature_names=feature_names,
        feature_summary=_feature_summary(feature_specs),
        routing_hints=_routing_hints(record, meta),
        image_preprocessing=(
            dict(record.preprocessing)
            if record.modality == "image" and record.preprocessing
            else None
        ),
    )


def _feature_summary(feature_specs: list[Any]) -> str:
    if not feature_specs:
        return "No structured feature metadata provided."

    dtype_counts: dict[str, int] = {}
    names: list[str] = []
    for feature in feature_specs:
        dtype = getattr(feature, "dtype", "unknown") or "unknown"
        dtype_counts[dtype] = dtype_counts.get(dtype, 0) + 1
        name = getattr(feature, "name", "")
        if name:
            names.append(name)

    counts = ", ".join(f"{dtype}: {count}" for dtype, count in sorted(dtype_counts.items()))
    preview = ", ".join(names[:_FEATURE_PREVIEW_LIMIT])
    suffix = "..." if len(names) > _FEATURE_PREVIEW_LIMIT else ""
    return f"{len(feature_specs)} features ({counts}). Preview: {preview}{suffix}"


def _routing_hints(record, meta) -> list[str]:
    hints: list[str] = []

    if record.modality and record.modality != "unknown":
        hints.append(f"{record.modality} input")
    if record.model_type and record.model_type != "unknown":
        hints.append(record.model_type)

    if meta:
        if meta.algorithm:
            hints.append(meta.algorithm)
        if meta.dataset.name:
            hints.append(meta.dataset.name)
        target_classes = list(meta.dataset.target_classes or [])
        if target_classes:
            hints.append("labels: " + ", ".join(target_classes[:3]))

    if record.classes:
        hints.append("classes: " + ", ".join(record.classes[:3]))

    return hints[:6]


def _trim_text(value: str) -> str:
    value = (value or "").strip()
    if len(value) <= _TEXT_PREVIEW_LIMIT:
        return value
    return value[: _TEXT_PREVIEW_LIMIT - 3].rstrip() + "..."
