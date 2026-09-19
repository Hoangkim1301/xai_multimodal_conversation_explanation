import numpy as np
import pandas as pd
import pytest
import torch

from src.xai.image_training import load_image_training_data


MNIST_PREPROCESSING = {
    "size": [28, 28],
    "color_mode": "grayscale",
    "normalize_mean": [0.1307],
    "normalize_std": [0.3081],
}


def write_mnist_csv(path, rows=2, label_first=False):
    pixels = np.zeros((rows, 784), dtype=np.uint8)
    pixels[:, 0] = 255
    labels = np.array([1, 9][:rows], dtype=np.int64)
    data = {f"pixel{i}": pixels[:, i] for i in range(784)}
    data["label"] = labels
    frame = pd.DataFrame(data)
    if label_first:
        frame = frame[["label", *[f"pixel{i}" for i in range(784)]]]
    frame.to_csv(path, index=False)
    return path


def test_load_image_training_data_reshapes_and_normalizes_mnist_csv(tmp_path):
    csv_path = write_mnist_csv(tmp_path / "mnist.csv", rows=2)

    data = load_image_training_data(
        csv_path,
        MNIST_PREPROCESSING,
        classes=[str(i) for i in range(10)],
    )

    assert tuple(data.inputs.shape) == (2, 1, 28, 28)
    assert data.inputs.dtype == torch.float32
    assert data.labels.tolist() == [1, 9]
    assert data.sample_count == 2
    assert data.features.shape == (2, 784)
    assert data.inputs[0, 0, 0, 0].item() == pytest.approx((1.0 - 0.1307) / 0.3081)


def test_load_image_training_data_accepts_label_first_kaggle_layout(tmp_path):
    csv_path = write_mnist_csv(tmp_path / "kaggle.csv", rows=1, label_first=True)

    data = load_image_training_data(csv_path, MNIST_PREPROCESSING)

    assert data.labels.tolist() == [1]
    assert tuple(data.inputs.shape) == (1, 1, 28, 28)


def test_load_image_training_data_binary_pixel_scale_uses_raw_byte_policy(tmp_path):
    pixels = np.zeros((1, 784), dtype=np.uint8)
    pixels[0, 0] = 1
    frame = pd.DataFrame({f"pixel{i}": pixels[:, i] for i in range(784)})
    frame["label"] = [1]
    csv_path = tmp_path / "low-intensity.csv"
    frame.to_csv(csv_path, index=False)

    data = load_image_training_data(csv_path, MNIST_PREPROCESSING)

    assert data.inputs[0, 0, 0, 0].item() == pytest.approx((1.0 / 255.0 - 0.1307) / 0.3081)


def test_load_image_training_data_rejects_wrong_pixel_count(tmp_path):
    frame = pd.DataFrame({"pixel0": [1], "label": [1]})
    csv_path = tmp_path / "bad.csv"
    frame.to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="784 pixel values"):
        load_image_training_data(csv_path, MNIST_PREPROCESSING)


def test_load_image_training_data_rejects_labels_outside_declared_classes(tmp_path):
    csv_path = write_mnist_csv(tmp_path / "bad-label.csv", rows=1)
    frame = pd.read_csv(csv_path)
    frame.loc[0, "label"] = 10
    frame.to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="outside the declared class set"):
        load_image_training_data(
            csv_path,
            MNIST_PREPROCESSING,
            classes=[str(i) for i in range(10)],
        )
