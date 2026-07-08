from dataclasses import dataclass
from pathlib import Path
from typing import Any

_INSTANCES: dict[str, "InstanceRecord"] = {}
_MAX_INSTANCES = 50
_LATEST_INSTANCE_ID: str | None = None
_INSTANCES_REGISTRY = "instances.json"


@dataclass
class InstanceRecord:
    instance_id: str
    instance_type: str
    path: Path
    original_name: str
    mime_type: str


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


def _persist() -> None:
    import json
    data = {
        "latest_instance_id": _LATEST_INSTANCE_ID,
        "instances": {
            iid: {
                "instance_id": r.instance_id,
                "instance_type": r.instance_type,
                "path": str(r.path),
                "original_name": r.original_name,
                "mime_type": r.mime_type,
            }
            for iid, r in _INSTANCES.items()
        },
    }
    _registry_path().write_text(json.dumps(data, indent=2), encoding="utf-8")


def _load_from_disk() -> None:
    import json
    from src.config.settings import settings

    global _LATEST_INSTANCE_ID

    registry = _registry_path()
    if not registry.exists():
        return

    try:
        data = json.loads(registry.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return

    _LATEST_INSTANCE_ID = data.get("latest_instance_id")

    for iid, entry in data.get("instances", {}).items():
        if iid in _INSTANCES:
            continue
        path = Path(entry["path"])
        if not path.exists():
            continue
        _INSTANCES[iid] = InstanceRecord(
            instance_id=entry["instance_id"],
            instance_type=entry["instance_type"],
            path=path,
            original_name=entry["original_name"],
            mime_type=entry["mime_type"],
        )


def store(record: InstanceRecord) -> None:
    global _LATEST_INSTANCE_ID
    _INSTANCES[record.instance_id] = record
    _LATEST_INSTANCE_ID = record.instance_id
    _persist()
    if len(_INSTANCES) > _MAX_INSTANCES:
        oldest = min(_INSTANCES.keys(), key=lambda key: id(_INSTANCES[key]))
        _INSTANCES.pop(oldest, None)


def get(instance_id: str) -> InstanceRecord | None:
    record = _INSTANCES.get(instance_id)
    if record is not None:
        return record
    _load_from_disk()
    return _INSTANCES.get(instance_id)


def get_latest_instance_id() -> str | None:
    if _LATEST_INSTANCE_ID is None:
        _load_from_disk()
    return _LATEST_INSTANCE_ID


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
    global _LATEST_INSTANCE_ID
    _INSTANCES.clear()
    _LATEST_INSTANCE_ID = None
