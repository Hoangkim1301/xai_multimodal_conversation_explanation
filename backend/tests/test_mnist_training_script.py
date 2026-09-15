import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import torch


SCRIPT_PATH = (
    Path(__file__).parents[2]
    / "uploads_temp"
    / "mnist_kaggle"
    / "train_mnist_image_model.py"
)


def load_training_script():
    spec = importlib.util.spec_from_file_location("mnist_training", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_kaggle_reader_returns_model_ready_tensors(tmp_path):
    pixels = np.zeros((20, 784), dtype=np.uint8)
    pixels[:, 0] = 255
    frame = pd.DataFrame({f"pixel{i}": pixels[:, i] for i in range(784)})
    frame.insert(0, "label", np.arange(20) % 10)
    csv_path = tmp_path / "mnist_train.csv"
    frame.to_csv(csv_path, index=False)

    images, labels = load_training_script().read_kaggle_mnist(
        csv_path,
        limit_per_class=2,
    )

    assert images.ndim == 4
    assert tuple(images.shape[1:]) == (1, 28, 28)
    assert images.dtype == torch.float32
    assert len(images) == len(labels) == 20
