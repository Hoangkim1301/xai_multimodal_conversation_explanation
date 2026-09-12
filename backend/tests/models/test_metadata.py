import math

import pytest
from pydantic import ValidationError

from src.models.metadata import ModelMetadata


def _metadata(image_preprocessing):
    return {
        "name": "CIFAR image model",
        "dataset": {"name": "CIFAR-10", "target_classes": ["cat", "dog"]},
        "image_preprocessing": image_preprocessing,
    }


def test_image_preprocessing_accepts_rgb_contract():
    metadata = ModelMetadata.model_validate(
        _metadata(
            {
                "size": [32, 32],
                "color_mode": "rgb",
                "resize_mode": "letterbox",
                "pad_value": 0.0,
                "normalize_mean": [0.5, 0.5, 0.5],
                "normalize_std": [0.5, 0.5, 0.5],
            }
        )
    )

    assert metadata.image_preprocessing.size == (32, 32)
    assert metadata.image_preprocessing.color_mode == "rgb"


def test_image_preprocessing_rejects_channel_statistic_mismatch():
    with pytest.raises(ValidationError):
        ModelMetadata.model_validate(
            _metadata(
                {
                    "size": [224, 224],
                    "color_mode": "rgb",
                    "resize_mode": "letterbox",
                    "normalize_mean": [0.5],
                    "normalize_std": [0.5],
                }
            )
        )


def test_image_preprocessing_rejects_non_positive_size():
    with pytest.raises(ValidationError):
        ModelMetadata.model_validate(
            _metadata(
                {
                    "size": [0, 32],
                    "color_mode": "rgb",
                    "resize_mode": "letterbox",
                }
            )
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("pad_value", math.nan),
        ("pad_value", math.inf),
        ("normalize_mean", [math.nan, 0.5, 0.5]),
        ("normalize_std", [0.5, math.inf, 0.5]),
    ],
)
def test_image_preprocessing_rejects_non_finite_values(field, value):
    image_preprocessing = {
        "size": [32, 32],
        "color_mode": "rgb",
        "resize_mode": "letterbox",
        "normalize_mean": [0.5, 0.5, 0.5],
        "normalize_std": [0.5, 0.5, 0.5],
    }
    image_preprocessing[field] = value

    with pytest.raises(ValidationError):
        ModelMetadata.model_validate(_metadata(image_preprocessing))
