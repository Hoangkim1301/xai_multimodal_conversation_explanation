"""Utilities for turning labeled image CSV files into model-ready data."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ImageTrainingData:
    """Validated image inputs and labels loaded from a training CSV."""

    inputs: Any
    labels: np.ndarray
    features: np.ndarray
    sample_count: int


def load_image_training_data(
    path: Path,
    preprocessing: dict,
    classes: list[str] | None = None,
) -> ImageTrainingData:
    """Read a labeled flattened-image CSV using the model's preprocessing contract.

    The label column may be named ``label``, ``target``, ``class``, or ``y``.
    When no recognized name is present, the final column is treated as the
    target, matching the generic training-data upload convention.

    Pixel values use the raw 0-255 byte scale and are divided by 255 before
    declared per-channel normalization is applied.
    """
    import torch

    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError("Image training data must contain at least one row")

    height, width = _image_size(preprocessing)
    channels = _channel_count(preprocessing)
    label_column = _label_column(frame)
    pixel_frame = frame.drop(columns=[label_column])
    expected_pixels = height * width * channels
    if pixel_frame.shape[1] != expected_pixels:
        raise ValueError(
            f"Image training data must contain {expected_pixels} pixel values "
            f"per row for {height}x{width} {preprocessing.get('color_mode', 'rgb')}; "
            f"found {pixel_frame.shape[1]}"
        )

    try:
        features = pixel_frame.to_numpy(dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Image pixel values must be numeric: {exc}") from exc
    if not np.isfinite(features).all():
        raise ValueError("Image pixel values must be finite")
    if features.min() < 0 or features.max() > 255:
        raise ValueError("Image pixel values must be between 0 and 255")

    scaled = features / 255.0
    image_nhwc = scaled.reshape(-1, height, width, channels)
    image_nchw = image_nhwc.transpose(0, 3, 1, 2)
    inputs = torch.from_numpy(np.ascontiguousarray(image_nchw)).float()
    inputs = _apply_normalization(inputs, preprocessing, channels)
    labels = _parse_labels(frame[label_column], classes)

    return ImageTrainingData(
        inputs=inputs,
        labels=labels,
        features=features,
        sample_count=len(frame),
    )


def _image_size(preprocessing: dict) -> tuple[int, int]:
    size = preprocessing.get("size")
    if not isinstance(size, (list, tuple)) or len(size) != 2:
        raise ValueError("Image preprocessing target size must be [height, width]")
    height, width = (int(size[0]), int(size[1]))
    if height <= 0 or width <= 0:
        raise ValueError("Image preprocessing size must contain positive dimensions")
    return height, width


def _channel_count(preprocessing: dict) -> int:
    color_mode = preprocessing.get("color_mode", "rgb")
    if color_mode == "grayscale":
        return 1
    if color_mode == "rgb":
        return 3
    raise ValueError(f"Unsupported image color mode: {color_mode}")


def _label_column(frame: pd.DataFrame) -> str:
    names = {str(column).strip().lower(): column for column in frame.columns}
    for candidate in ("label", "target", "class", "y"):
        if candidate in names:
            return names[candidate]
    return frame.columns[-1]


def _parse_labels(values: pd.Series, classes: list[str] | None) -> np.ndarray:
    raw_strings = values.astype(str).str.strip().tolist()
    if classes:
        class_names = [str(value) for value in classes]
        class_indices = {name: index for index, name in enumerate(class_names)}
        if all(value in class_indices for value in raw_strings):
            return np.asarray([class_indices[value] for value in raw_strings], dtype=np.int64)

    try:
        numeric = pd.to_numeric(values, errors="raise").to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Image labels must be numeric or match the declared classes") from exc
    if not np.isfinite(numeric).all() or not np.equal(numeric, np.floor(numeric)).all():
        raise ValueError("Image labels must be finite integers")

    labels = numeric.astype(np.int64)
    if classes and (labels.min() < 0 or labels.max() >= len(classes)):
        raise ValueError("Image labels are outside the declared class set")
    if labels.min() < 0:
        raise ValueError("Image labels must be non-negative")
    return labels


def _apply_normalization(inputs: Any, preprocessing: dict, channels: int) -> Any:
    mean = preprocessing.get("normalize_mean") or []
    std = preprocessing.get("normalize_std") or []
    if not mean and not std:
        return inputs
    if len(mean) != channels or len(std) != channels:
        raise ValueError("Image normalization mean/std must match the color channels")
    import torch

    mean_tensor = torch.tensor(mean, dtype=inputs.dtype).view(1, channels, 1, 1)
    std_tensor = torch.tensor(std, dtype=inputs.dtype).view(1, channels, 1, 1)
    if torch.any(std_tensor <= 0):
        raise ValueError("Image normalization standard deviations must be positive")
    return (inputs - mean_tensor) / std_tensor


__all__ = ["ImageTrainingData", "load_image_training_data"]
