from pathlib import Path
import math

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


def test_undersized_square_image_is_upscaled_to_model_size(monkeypatch, tmp_path):
    instance_id = _store_image(monkeypatch, tmp_path, size=(16, 16))

    tensor, info = instance_store.load_tensor_with_info(
        instance_id,
        {"size": [32, 32], "color_mode": "rgb", "resize_mode": "letterbox"},
    )

    assert tuple(tensor.shape) == (1, 3, 32, 32)
    assert info.original_size == {"width": 16, "height": 16}
    assert info.resized_content_size == {"width": 32, "height": 32}
    assert info.padding == {"left": 0, "top": 0, "right": 0, "bottom": 0}
    assert info.resize_applied is True


def test_load_tensor_keeps_legacy_tensor_only_return_type(monkeypatch, tmp_path):
    instance_id = _store_image(monkeypatch, tmp_path, size=(32, 32))

    tensor = instance_store.load_tensor(
        instance_id,
        {"size": [32, 32], "color_mode": "rgb", "resize_mode": "letterbox"},
    )

    assert tuple(tensor.shape) == (1, 3, 32, 32)


def test_image_inference_requires_a_declared_target_size(monkeypatch, tmp_path):
    instance_id = _store_image(monkeypatch, tmp_path, size=(32, 32))

    with pytest.raises(ValueError, match="target size"):
        instance_store.load_tensor_with_info(
            instance_id,
            {"color_mode": "rgb", "resize_mode": "letterbox"},
        )


def test_declared_target_size_cannot_use_resize_mode_none(monkeypatch, tmp_path):
    instance_id = _store_image(monkeypatch, tmp_path, size=(32, 32))

    with pytest.raises(ValueError, match="resize_mode.*none"):
        instance_store.load_tensor_with_info(
            instance_id,
            {"size": [224, 224], "color_mode": "rgb", "resize_mode": "none"},
        )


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


def test_runtime_rejects_non_finite_normalization_values(monkeypatch, tmp_path):
    instance_id = _store_image(monkeypatch, tmp_path, size=(32, 32))

    with pytest.raises(ValueError, match="finite"):
        instance_store.load_tensor_with_info(
            instance_id,
            {
                "size": [32, 32],
                "color_mode": "rgb",
                "resize_mode": "letterbox",
                "normalize_mean": [math.inf, 0.5, 0.5],
                "normalize_std": [0.5, 0.5, 0.5],
            },
        )


def test_tensor_loading_closes_source_image(monkeypatch, tmp_path):
    instance_id = _store_image(monkeypatch, tmp_path, size=(32, 32))
    from PIL import Image as pil_image

    opened = []
    real_open = pil_image.open

    def tracking_open(path):
        source = real_open(path)

        class TrackedImage:
            entered = False
            exited = False

            def __enter__(self):
                self.entered = True
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                self.exited = True
                source.close()

            def __getattr__(self, name):
                return getattr(source, name)

        image = TrackedImage()
        opened.append(image)
        return image

    monkeypatch.setattr(pil_image, "open", tracking_open)

    instance_store.load_tensor_with_info(
        instance_id,
        {"size": [32, 32], "color_mode": "rgb", "resize_mode": "letterbox"},
    )

    assert opened[0].entered is True
    assert opened[0].exited is True


def test_oversized_decoded_image_is_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "max_image_pixels", 100, raising=False)
    instance_id = _store_image(monkeypatch, tmp_path, size=(11, 10))

    with pytest.raises(ValueError, match="too large"):
        instance_store.load_tensor_with_info(
            instance_id,
            {"size": [32, 32], "color_mode": "rgb", "resize_mode": "letterbox"},
        )
