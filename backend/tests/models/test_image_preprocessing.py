from pathlib import Path

import pytest

from PIL import Image

from src.config.settings import settings
from src.models import instance_store


def _store_image(monkeypatch, tmp_path: Path, size: tuple[int, int]) -> str:
    monkeypatch.setattr(settings, "upload_dir", str(tmp_path))
    instance_store.clear()
    instances_dir = instance_store.get_instances_dir()
    image_path = instances_dir / "input.png"
    Image.new("RGB", size, color=(255, 0, 0)).save(image_path)
    record = instance_store.InstanceRecord(
        instance_id="image-1",
        instance_type="image",
        path=image_path,
        original_name="input.png",
        mime_type="image/png",
    )
    instance_store.store(record)
    return record.instance_id


def test_landscape_image_is_resized_and_padded_to_32x32(monkeypatch, tmp_path):
    instance_id = _store_image(monkeypatch, tmp_path, size=(640, 480))

    tensor, info = instance_store.load_tensor_with_info(
        instance_id,
        {"size": [32, 32], "color_mode": "rgb", "resize_mode": "letterbox"},
    )

    assert tuple(tensor.shape) == (1, 3, 32, 32)
    assert info.original_size == {"width": 640, "height": 480}
    assert info.resized_content_size == {"width": 32, "height": 24}
    assert info.padding == {"left": 0, "top": 4, "right": 0, "bottom": 4}
    assert info.transformed is True


def test_portrait_image_is_resized_and_padded_to_32x32(monkeypatch, tmp_path):
    instance_id = _store_image(monkeypatch, tmp_path, size=(480, 640))

    tensor, info = instance_store.load_tensor_with_info(
        instance_id,
        {"size": [32, 32], "color_mode": "rgb", "resize_mode": "letterbox"},
    )

    assert tuple(tensor.shape) == (1, 3, 32, 32)
    assert info.resized_content_size == {"width": 24, "height": 32}
    assert info.padding == {"left": 4, "top": 0, "right": 4, "bottom": 0}


def test_load_tensor_keeps_legacy_tensor_only_return_type(monkeypatch, tmp_path):
    instance_id = _store_image(monkeypatch, tmp_path, size=(32, 32))

    tensor = instance_store.load_tensor(
        instance_id,
        {"size": [32, 32], "color_mode": "rgb", "resize_mode": "letterbox"},
    )

    assert tuple(tensor.shape) == (1, 3, 32, 32)


def test_empty_normalization_lists_are_a_noop(monkeypatch, tmp_path):
    instance_id = _store_image(monkeypatch, tmp_path, size=(32, 32))

    tensor, info = instance_store.load_tensor_with_info(
        instance_id,
        {
            "size": [32, 32],
            "color_mode": "rgb",
            "resize_mode": "letterbox",
            "normalize_mean": [],
            "normalize_std": [],
        },
    )

    assert tuple(tensor.shape) == (1, 3, 32, 32)
    assert info.normalization_applied is False


def test_grayscale_normalization_matches_single_channel(monkeypatch, tmp_path):
    instance_id = _store_image(monkeypatch, tmp_path, size=(16, 16))

    tensor, info = instance_store.load_tensor_with_info(
        instance_id,
        {
            "size": [8, 8],
            "color_mode": "grayscale",
            "resize_mode": "letterbox",
            "normalize_mean": [0.5],
            "normalize_std": [0.5],
        },
    )

    assert tuple(tensor.shape) == (1, 1, 8, 8)
    assert info.color_mode == "grayscale"
    assert info.normalization_applied is True


def test_oversized_decoded_image_is_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "max_image_pixels", 100, raising=False)
    instance_id = _store_image(monkeypatch, tmp_path, size=(11, 10))

    with pytest.raises(ValueError, match="too large"):
        instance_store.load_tensor_with_info(
            instance_id,
            {"size": [32, 32], "color_mode": "rgb", "resize_mode": "letterbox"},
        )
