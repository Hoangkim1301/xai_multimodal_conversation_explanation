"""Best-effort metadata inspection for uploaded model artifacts."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from src.models.loader import ModelRecord, load_model

Confidence = Literal["high", "medium", "low", "unknown"]


@dataclass(frozen=True)
class InspectionField:
    """A suggested upload value and the evidence supporting it."""

    value: Any | None = None
    source: str = "unavailable"
    confidence: Confidence = "unknown"


@dataclass(frozen=True)
class ModelInspection:
    """Metadata suggestions extracted without registering the model."""

    model_type: str
    framework: str
    modality: str
    fields: dict[str, InspectionField]


_FIELD_NAMES = (
    "model_name",
    "algorithm",
    "description",
    "training_notes",
    "dataset_name",
    "feature_specs",
    "target_classes",
    "image_preprocessing",
)


def inspect_model(path: Path) -> ModelInspection:
    """Load a model and return conservative metadata suggestions."""
    record = load_model(path)
    embedded = _embedded_metadata(record.model)
    fields = {name: InspectionField() for name in _FIELD_NAMES}

    fields["model_name"] = InspectionField(
        value=path.stem,
        source="filename",
        confidence="high",
    )
    fields["algorithm"] = _algorithm_field(record.model)
    fields["target_classes"] = _target_classes_field(record)
    fields["feature_specs"] = _feature_specs_field(record.model)
    fields["image_preprocessing"] = _image_preprocessing_field(record.model)

    if embedded:
        _apply_embedded_fields(fields, embedded)

    if fields["dataset_name"].value is None:
        fields["dataset_name"] = InspectionField(
            value=path.stem,
            source="filename",
            confidence="low",
        )

    return ModelInspection(
        model_type=record.model_type,
        framework=record.framework,
        modality=record.modality,
        fields=fields,
    )


def _algorithm_field(model: Any) -> InspectionField:
    estimator = _final_estimator(model)
    class_name = type(estimator).__name__
    if class_name in {"Pipeline", "ScriptModule", "RecursiveScriptModule", "Sequential"}:
        return InspectionField()
    return InspectionField(
        value=class_name,
        source="model class",
        confidence="high",
    )


def _target_classes_field(record: ModelRecord) -> InspectionField:
    if not record.classes:
        return InspectionField()
    return InspectionField(
        value=list(record.classes),
        source="model.classes_",
        confidence="high",
    )


def _feature_specs_field(model: Any) -> InspectionField:
    transformer = _find_column_transformer(model)
    if transformer is None:
        return InspectionField()

    specs: list[dict[str, str]] = []
    for _, step, columns in getattr(transformer, "transformers_", []):
        if step == "drop":
            continue
        dtype = _transformer_dtype(step)
        names = _column_names(transformer, columns)
        if dtype is None or not names:
            return InspectionField()
        specs.extend({"name": name, "dtype": dtype} for name in names)

    if not specs:
        return InspectionField()
    return InspectionField(
        value=specs,
        source="fitted ColumnTransformer",
        confidence="high",
    )


def _image_preprocessing_field(model: Any) -> InspectionField:
    value = getattr(model, "image_preprocessing", None)
    if not isinstance(value, dict) or not value.get("size"):
        return InspectionField()
    return InspectionField(
        value=dict(value),
        source="model.image_preprocessing",
        confidence="high",
    )


def _final_estimator(model: Any) -> Any:
    current = model
    seen: set[int] = set()
    while hasattr(current, "steps") and getattr(current, "steps", None):
        marker = id(current)
        if marker in seen:
            break
        seen.add(marker)
        current = current.steps[-1][1]
    return current


def _find_column_transformer(model: Any) -> Any | None:
    current = model
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if hasattr(current, "transformers_"):
            return current
        steps = getattr(current, "steps", None)
        if not steps:
            break
        for _, step in steps:
            found = _find_column_transformer(step)
            if found is not None:
                return found
        break
    return None


def _transformer_dtype(transformer: Any) -> str | None:
    if transformer == "passthrough":
        return None
    if _contains_transformer(transformer, "OneHotEncoder"):
        return "category"
    if _contains_transformer(transformer, "StandardScaler"):
        return "float"
    return None


def _contains_transformer(transformer: Any, class_name: str) -> bool:
    if type(transformer).__name__ == class_name:
        return True
    steps = getattr(transformer, "steps", None)
    return bool(steps) and any(_contains_transformer(step, class_name) for _, step in steps)


def _column_names(transformer: Any, columns: Any) -> list[str]:
    if isinstance(columns, str):
        return [columns]
    if hasattr(columns, "tolist"):
        columns = columns.tolist()
    if not isinstance(columns, (list, tuple)):
        return []

    input_names = getattr(transformer, "feature_names_in_", None)
    if input_names is not None and hasattr(input_names, "tolist"):
        input_names = input_names.tolist()

    names: list[str] = []
    for column in columns:
        if isinstance(column, int) and isinstance(input_names, list):
            if 0 <= column < len(input_names):
                names.append(str(input_names[column]))
        else:
            names.append(str(column))
    return names


def _embedded_metadata(model: Any) -> dict[str, Any]:
    value = getattr(model, "metadata", None)
    return value if isinstance(value, dict) else {}


def _apply_embedded_fields(fields: dict[str, InspectionField], metadata: dict[str, Any]) -> None:
    direct_fields = {
        "model_name": "name",
        "algorithm": "algorithm",
        "description": "description",
        "training_notes": "training_notes",
    }
    for field_name, metadata_name in direct_fields.items():
        value = metadata.get(metadata_name)
        if value:
            fields[field_name] = InspectionField(
                value=str(value),
                source="embedded metadata",
                confidence="medium",
            )

    dataset = metadata.get("dataset")
    if isinstance(dataset, dict) and dataset.get("name"):
        fields["dataset_name"] = InspectionField(
            value=str(dataset["name"]),
            source="embedded metadata",
            confidence="medium",
        )
