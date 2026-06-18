import shutil
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_INSTANCES: dict[str, "InstanceRecord"] = {}
_MAX_INSTANCES = 50


@dataclass
class InstanceRecord:
    instance_id: str
    instance_type: str       # "image", "text"
    path: Path
    original_name: str
    mime_type: str


def store(record: InstanceRecord) -> None:
    _INSTANCES[record.instance_id] = record
    if len(_INSTANCES) > _MAX_INSTANCES:
        oldest = min(_INSTANCES.keys(), key=lambda k: id(_INSTANCES[k]))
        _INSTANCES.pop(oldest, None)


def get(instance_id: str) -> InstanceRecord | None:
    return _INSTANCES.get(instance_id)


def load_instance(instance_id: str) -> Any:
    """Load an instance and return it in a format the explainer expects.

    For images: returns a preprocessed 4D float tensor (1, C, H, W).
    For text: returns the raw text string.
    """
    record = _INSTANCES.get(instance_id)
    if record is None:
        return None

    if record.instance_type == "image":
        return load_tensor(instance_id)
    if record.instance_type == "text":
        return record.path.read_text(encoding="utf-8")
    return None


def load_tensor(instance_id: str):
    """Convenience: load image as tensor, or None."""
    import torch
    from PIL import Image
    import numpy as np

    record = _INSTANCES.get(instance_id)
    if record is None or record.instance_type != "image":
        return None
    img = Image.open(record.path).convert("RGB")
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = arr.transpose(2, 0, 1)  # HWC → CHW
    tensor = torch.from_numpy(arr).unsqueeze(0)  # → (1, C, H, W)
    return tensor


def clear() -> None:
    _INSTANCES.clear()
