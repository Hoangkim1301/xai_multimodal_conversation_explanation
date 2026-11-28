"""Durable uploaded-instance storage with optional LangGraph thread ownership."""

import json
import math
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_INSTANCES: dict[str, "InstanceRecord"] = {}
_THREAD_INSTANCES: dict[str, str] = {}
_INSTANCES_REGISTRY = "instances.json"
_REGISTRY_VERSION = 2
_LOADED_FROM_DISK = False
_REGISTRY_SIGNATURE: tuple[int, int] | None = None


@dataclass
class InstanceRecord:
    instance_id: str
    instance_type: str
    path: Path
    original_name: str
    mime_type: str
    thread_id: str | None = None


@dataclass(frozen=True)
class ImageTransformInfo:
    """Describe how an uploaded image was prepared for model inference."""

    original_size: dict[str, int]
    resized_content_size: dict[str, int]
    model_input_size: dict[str, int]
    scale: float
    padding: dict[str, int]
    color_mode: str
    resize_mode: str
    resize_applied: bool
    normalization_applied: bool
    color_conversion_applied: bool = False

    @property
    def transformed(self) -> bool:
        return self.resize_applied or self.normalization_applied or self.color_conversion_applied

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_size": dict(self.original_size),
            "model_input_size": dict(self.model_input_size),
            "resize_applied": self.resize_applied,
            "resize_mode": self.resize_mode,
            "resized_content_size": dict(self.resized_content_size),
            "padding": dict(self.padding),
            "color_mode": self.color_mode,
            "color_conversion_applied": self.color_conversion_applied,
            "normalization_applied": self.normalization_applied,
            "transformed": self.transformed,
        }


def get_instances_dir() -> Path:
    """Return the shared instance upload directory (absolute, based on UPLOAD_DIR)."""
    from src.config.settings import settings

    upload_dir = Path(settings.upload_dir)
    instances_dir = upload_dir / "instances"
    instances_dir.mkdir(parents=True, exist_ok=True)
    return instances_dir


_instances_dir = get_instances_dir


def _registry_path() -> Path:
    return _instances_dir() / _INSTANCES_REGISTRY


def _path_is_in_instances_dir(path: Path) -> bool:
    """Avoid deleting files outside the dedicated instance directory."""
    try:
        path.resolve().relative_to(_instances_dir().resolve())
        return True
    except (OSError, ValueError):
        return False


def _delete_record_file(record: InstanceRecord) -> None:
    if _path_is_in_instances_dir(record.path):
        record.path.unlink(missing_ok=True)


def _registry_signature() -> tuple[int, int] | None:
    try:
        stat = _registry_path().stat()
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size


def _persist() -> None:
    global _REGISTRY_SIGNATURE

    data = {
        "version": _REGISTRY_VERSION,
        "instances": {
            instance_id: {
                "instance_id": record.instance_id,
                "instance_type": record.instance_type,
                "path": str(record.path),
                "original_name": record.original_name,
                "mime_type": record.mime_type,
                "thread_id": record.thread_id,
            }
            for instance_id, record in _INSTANCES.items()
        },
        "thread_instances": _THREAD_INSTANCES,
    }
    _registry_path().write_text(json.dumps(data, indent=2), encoding="utf-8")
    _REGISTRY_SIGNATURE = _registry_signature()


def _purge_legacy_records(data: dict[str, Any]) -> None:
    """Remove pre-v2 unowned uploads during the explicit lifecycle migration."""
    for entry in data.get("instances", {}).values():
        path_value = entry.get("path") if isinstance(entry, dict) else None
        if not isinstance(path_value, str):
            continue
        path = Path(path_value)
        if _path_is_in_instances_dir(path):
            path.unlink(missing_ok=True)


def _load_from_disk() -> None:
    global _LOADED_FROM_DISK, _REGISTRY_SIGNATURE

    signature = _registry_signature()
    if _LOADED_FROM_DISK and signature == _REGISTRY_SIGNATURE:
        return

    _INSTANCES.clear()
    _THREAD_INSTANCES.clear()
    registry = _registry_path()
    if not registry.exists():
        _REGISTRY_SIGNATURE = None
        _LOADED_FROM_DISK = True
        return

    try:
        data = json.loads(registry.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        _REGISTRY_SIGNATURE = signature
        _LOADED_FROM_DISK = True
        return

    if data.get("version") != _REGISTRY_VERSION:
        _purge_legacy_records(data)
        _INSTANCES.clear()
        _THREAD_INSTANCES.clear()
        _persist()
        _LOADED_FROM_DISK = True
        return

    for instance_id, entry in data.get("instances", {}).items():
        if not isinstance(entry, dict) or instance_id in _INSTANCES:
            continue
        path = Path(entry.get("path", ""))
        if not path.exists() or not _path_is_in_instances_dir(path):
            continue
        _INSTANCES[instance_id] = InstanceRecord(
            instance_id=entry["instance_id"],
            instance_type=entry["instance_type"],
            path=path,
            original_name=entry["original_name"],
            mime_type=entry["mime_type"],
            thread_id=entry.get("thread_id"),
        )

    for thread_id, instance_id in data.get("thread_instances", {}).items():
        record = _INSTANCES.get(instance_id)
        if record is not None and record.thread_id == thread_id:
            _THREAD_INSTANCES[thread_id] = instance_id

    _REGISTRY_SIGNATURE = signature
    _LOADED_FROM_DISK = True


def store(record: InstanceRecord) -> None:
    """Store an unowned instance for direct API callers."""
    _load_from_disk()
    if record.thread_id is not None:
        raise ValueError("Use replace_for_thread() for thread-owned instances.")
    _INSTANCES[record.instance_id] = record
    _persist()


def replace_for_thread(record: InstanceRecord, *, keep_previous: bool = False) -> None:
    """Make ``record`` the sole active instance for its owning chat thread."""
    if not record.thread_id:
        raise ValueError("thread_id is required for a thread-owned instance.")

    _load_from_disk()
    previous_id = _THREAD_INSTANCES.get(record.thread_id)
    previous_record = _INSTANCES.get(previous_id) if previous_id else None
    replacing = previous_record is not None and previous_record.instance_id != record.instance_id

    _INSTANCES[record.instance_id] = record
    if replacing and not keep_previous:
        _INSTANCES.pop(previous_record.instance_id, None)
    _THREAD_INSTANCES[record.thread_id] = record.instance_id
    try:
        _persist()
    except OSError:
        _INSTANCES.pop(record.instance_id, None)
        if previous_record is None:
            _THREAD_INSTANCES.pop(record.thread_id, None)
        else:
            _INSTANCES[previous_record.instance_id] = previous_record
            _THREAD_INSTANCES[record.thread_id] = previous_id
        raise

    if replacing and not keep_previous:
        with suppress(OSError):
            _delete_record_file(previous_record)


def get(instance_id: str) -> InstanceRecord | None:
    _load_from_disk()
    return _INSTANCES.get(instance_id)


def get_for_thread(thread_id: str) -> InstanceRecord | None:
    """Return the current attachment owned by one chat thread."""
    _load_from_disk()
    instance_id = _THREAD_INSTANCES.get(thread_id)
    return _INSTANCES.get(instance_id) if instance_id else None


def get_for_thread_by_id(thread_id: str, instance_id: str) -> InstanceRecord | None:
    """Return a specific stored attachment if it belongs to ``thread_id``."""
    _load_from_disk()
    record = _INSTANCES.get(instance_id)
    if record is not None and record.thread_id == thread_id:
        return record
    return None


def delete_for_thread(thread_id: str) -> bool:
    """Delete all stored attachments owned by a chat thread. Safe to call repeatedly."""
    _load_from_disk()
    matching_ids = [
        instance_id
        for instance_id, record in _INSTANCES.items()
        if record.thread_id == thread_id
    ]
    active_id = _THREAD_INSTANCES.get(thread_id)
    if active_id and active_id not in matching_ids:
        matching_ids.append(active_id)

    if not matching_ids:
        return False

    for instance_id in matching_ids:
        record = _INSTANCES.get(instance_id)
        if record is not None:
            _delete_record_file(record)
        _INSTANCES.pop(instance_id, None)
    _THREAD_INSTANCES.pop(thread_id, None)
    _persist()
    return True


def load_instance(instance_id: str) -> Any:
    """Load an instance in the format expected by the explainers."""
    record = get(instance_id)
    if record is None:
        return None

    if record.instance_type == "image":
        return load_tensor(instance_id)
    if record.instance_type == "text":
        return record.path.read_text(encoding="utf-8")
    return None


def load_image(instance_id: str, color_mode: str = "rgb") -> Any | None:
    """Load a detached display copy of an image without model preprocessing."""
    from PIL import Image

    record = get(instance_id)
    if record is None or record.instance_type != "image":
        return None
    if color_mode not in {"rgb", "grayscale"}:
        raise ValueError(f"Unsupported image color mode: {color_mode}")

    with Image.open(record.path) as image:
        converted = image.convert("L" if color_mode == "grayscale" else "RGB")
        return converted.copy()


def load_tensor(instance_id: str, preprocessing: dict | None = None):
    """Load an image instance as a 4D tensor."""
    loaded = load_tensor_with_info(instance_id, preprocessing=preprocessing)
    return loaded[0] if loaded is not None else None


def load_tensor_with_info(
    instance_id: str, preprocessing: dict | None = None
) -> tuple[Any, ImageTransformInfo] | None:
    """Load an image tensor and describe its model-input transformation."""
    from PIL import Image

    record = get(instance_id)
    if record is None or record.instance_type != "image":
        return None

    with Image.open(record.path) as source_image:
        return prepare_pil_image_with_info(source_image, preprocessing=preprocessing)


def prepare_pil_image_with_info(
    source_image: Any, preprocessing: dict | None = None
) -> tuple[Any, ImageTransformInfo]:
    """Apply the classifier's declared preprocessing contract to an in-memory PIL image."""
    import numpy as np
    import torch
    from PIL import Image

    from src.config.settings import settings

    preprocessing = preprocessing or {}
    color_mode = preprocessing.get("color_mode", "rgb")
    if color_mode not in {"rgb", "grayscale"}:
        raise ValueError(f"Unsupported image color mode: {color_mode}")

    original_width, original_height = source_image.size
    source_mode = source_image.mode
    img = source_image.convert("L" if color_mode == "grayscale" else "RGB").copy()
    if original_width * original_height > settings.max_image_pixels:
        raise ValueError("Decoded image is too large")
    target_mode = "L" if color_mode == "grayscale" else "RGB"

    size = preprocessing.get("size")
    if isinstance(size, (list, tuple)) and len(size) == 2:
        target_height, target_width = int(size[0]), int(size[1])
        if target_height <= 0 or target_width <= 0:
            raise ValueError("Image preprocessing size must contain positive dimensions")
    else:
        raise ValueError("Image preprocessing target size must be [height, width]")

    resize_mode = preprocessing.get("resize_mode", "letterbox")
    if resize_mode not in {"letterbox", "none"}:
        raise ValueError(f"Unsupported image resize mode: {resize_mode}")
    if resize_mode == "none":
        raise ValueError("resize_mode 'none' cannot be used with a declared target size")

    if resize_mode == "letterbox":
        scale = min(target_width / original_width, target_height / original_height)
        content_width = max(1, round(original_width * scale))
        content_height = max(1, round(original_height * scale))
        left = (target_width - content_width) // 2
        top = (target_height - content_height) // 2
        resized = img.resize((content_width, content_height), Image.Resampling.BILINEAR)
        pad_value = float(preprocessing.get("pad_value", 0.0))
        if not math.isfinite(pad_value) or not 0 <= pad_value <= 1:
            raise ValueError("Image padding value must be finite and between 0 and 1")
        pad_byte = round(pad_value * 255)
        fill = pad_byte if color_mode == "grayscale" else (pad_byte,) * 3
        canvas = Image.new(img.mode, (target_width, target_height), color=fill)
        canvas.paste(resized, (left, top))
        img = canvas
        padding = {
            "left": left,
            "top": top,
            "right": target_width - content_width - left,
            "bottom": target_height - content_height - top,
        }
        resized_content_size = {"width": content_width, "height": content_height}
    else:
        scale = 1.0
        padding = {"left": 0, "top": 0, "right": 0, "bottom": 0}
        resized_content_size = {"width": original_width, "height": original_height}

    arr = np.array(img, dtype=np.float32) / 255.0
    arr = arr[None, :, :] if arr.ndim == 2 else arr.transpose(2, 0, 1)

    tensor = torch.from_numpy(arr)

    mean = preprocessing.get("normalize_mean")
    std = preprocessing.get("normalize_std")
    if (
        isinstance(mean, (list, tuple))
        and isinstance(std, (list, tuple))
        and len(mean) == len(std)
        and len(mean) > 0
    ):
        if len(mean) not in (0, 1 if color_mode == "grayscale" else 3):
            raise ValueError("Image normalization statistics do not match color mode")
        try:
            numeric_mean = [float(value) for value in mean]
            numeric_std = [float(value) for value in std]
        except (TypeError, ValueError):
            raise ValueError("Image normalization statistics must be numeric") from None
        if any(not math.isfinite(value) for value in [*numeric_mean, *numeric_std]):
            raise ValueError("Image normalization statistics must be finite")
        if any(value <= 0 for value in numeric_std):
            raise ValueError("Image normalization standard deviations must be non-zero")
        mean_tensor = torch.tensor(numeric_mean, dtype=tensor.dtype).view(-1, 1, 1)
        std_tensor = torch.tensor(numeric_std, dtype=tensor.dtype).view(-1, 1, 1)
        tensor = (tensor - mean_tensor) / std_tensor

    info = ImageTransformInfo(
        original_size={"width": original_width, "height": original_height},
        resized_content_size=resized_content_size,
        model_input_size={"width": target_width, "height": target_height},
        scale=scale,
        padding=padding,
        color_mode=color_mode,
        resize_mode=resize_mode,
        resize_applied=(
            original_width != target_width
            or original_height != target_height
            or any(padding.values())
        ),
        normalization_applied=(isinstance(mean, list) and len(mean) > 0),
        color_conversion_applied=(source_mode != target_mode),
    )
    return tensor.unsqueeze(0), info


def clear() -> None:
    """Clear only process-local caches; used by tests between isolated stores."""
    global _LOADED_FROM_DISK, _REGISTRY_SIGNATURE

    _INSTANCES.clear()
    _THREAD_INSTANCES.clear()
    _LOADED_FROM_DISK = False
    _REGISTRY_SIGNATURE = None
