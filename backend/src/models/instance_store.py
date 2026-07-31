"""Durable uploaded-instance storage with optional LangGraph thread ownership."""

from dataclasses import dataclass
import json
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


def replace_for_thread(record: InstanceRecord) -> None:
    """Make ``record`` the sole active instance for its owning chat thread."""
    if not record.thread_id:
        raise ValueError("thread_id is required for a thread-owned instance.")

    _load_from_disk()
    previous_id = _THREAD_INSTANCES.get(record.thread_id)
    previous_record = _INSTANCES.get(previous_id) if previous_id else None

    _INSTANCES[record.instance_id] = record
    _THREAD_INSTANCES[record.thread_id] = record.instance_id
    try:
        _persist()
    except OSError:
        _INSTANCES.pop(record.instance_id, None)
        if previous_id is None:
            _THREAD_INSTANCES.pop(record.thread_id, None)
        else:
            _THREAD_INSTANCES[record.thread_id] = previous_id
        raise

    if previous_record is not None and previous_record.instance_id != record.instance_id:
        try:
            _delete_record_file(previous_record)
        except OSError:
            _INSTANCES.pop(record.instance_id, None)
            _THREAD_INSTANCES[record.thread_id] = previous_record.instance_id
            _persist()
            raise
        _INSTANCES.pop(previous_record.instance_id, None)
        _persist()


def get(instance_id: str) -> InstanceRecord | None:
    _load_from_disk()
    return _INSTANCES.get(instance_id)


def get_for_thread(thread_id: str) -> InstanceRecord | None:
    """Return the current attachment owned by one chat thread."""
    _load_from_disk()
    instance_id = _THREAD_INSTANCES.get(thread_id)
    return _INSTANCES.get(instance_id) if instance_id else None


def delete_for_thread(thread_id: str) -> bool:
    """Delete a thread's active instance and its file. Safe to call repeatedly."""
    _load_from_disk()
    instance_id = _THREAD_INSTANCES.get(thread_id)
    if not instance_id:
        return False

    record = _INSTANCES.get(instance_id)
    if record is not None:
        _delete_record_file(record)
    _THREAD_INSTANCES.pop(thread_id, None)
    _INSTANCES.pop(instance_id, None)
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


def load_tensor(instance_id: str, preprocessing: dict | None = None):
    """Load an image instance as a 4D tensor."""
    import numpy as np
    import torch
    from PIL import Image

    record = get(instance_id)
    if record is None or record.instance_type != "image":
        return None

    preprocessing = preprocessing or {}
    color_mode = preprocessing.get("color_mode", "rgb")

    img = Image.open(record.path)
    if color_mode == "grayscale":
        img = img.convert("L")
    else:
        img = img.convert("RGB")

    size = preprocessing.get("size")
    if isinstance(size, (list, tuple)) and len(size) == 2:
        height, width = int(size[0]), int(size[1])
        img = img.resize((width, height))

    arr = np.array(img, dtype=np.float32) / 255.0
    if arr.ndim == 2:
        arr = arr[None, :, :]
    else:
        arr = arr.transpose(2, 0, 1)

    tensor = torch.from_numpy(arr)

    mean = preprocessing.get("normalize_mean")
    std = preprocessing.get("normalize_std")
    if isinstance(mean, list) and isinstance(std, list) and len(mean) == len(std):
        mean_tensor = torch.tensor(mean, dtype=tensor.dtype).view(-1, 1, 1)
        std_tensor = torch.tensor(std, dtype=tensor.dtype).view(-1, 1, 1)
        tensor = (tensor - mean_tensor) / std_tensor

    return tensor.unsqueeze(0)


def clear() -> None:
    """Clear only process-local caches; used by tests between isolated stores."""
    global _LOADED_FROM_DISK, _REGISTRY_SIGNATURE

    _INSTANCES.clear()
    _THREAD_INSTANCES.clear()
    _LOADED_FROM_DISK = False
    _REGISTRY_SIGNATURE = None
