"""Build the demo image classifier from the public Kaggle MNIST CSV."""

import argparse
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset


KAGGLE_URL = "https://www.kaggle.com/api/v1/datasets/download/oddrationale/mnist-in-csv"
IMAGE_SIZE = (28, 28)
CLASS_NAMES = [str(index) for index in range(10)]
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


def _label_column(frame: pd.DataFrame) -> str:
    names = {str(column).strip().lower(): column for column in frame.columns}
    for candidate in ("label", "target", "class", "y"):
        if candidate in names:
            return names[candidate]
    return frame.columns[0]


def _read_frame(csv_path: Path, limit_per_class: int | None = None) -> pd.DataFrame:
    frame = pd.read_csv(csv_path)
    label_column = _label_column(frame)
    pixel_frame = frame.drop(columns=[label_column])
    if pixel_frame.shape[1] != IMAGE_SIZE[0] * IMAGE_SIZE[1]:
        raise ValueError(
            f"Expected 784 pixel columns, found {pixel_frame.shape[1]} in {csv_path}"
        )
    if limit_per_class is not None:
        frame = (
            frame.groupby(label_column, sort=True, group_keys=False)
            .head(limit_per_class)
            .reset_index(drop=True)
        )
    return frame


def read_kaggle_mnist(
    csv_path: Path,
    limit_per_class: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read a Kaggle MNIST CSV and return normalized NCHW tensors."""
    frame = _read_frame(csv_path, limit_per_class=limit_per_class)
    label_column = _label_column(frame)
    pixels = frame.drop(columns=[label_column]).to_numpy(dtype=np.float32)
    labels = pd.to_numeric(frame[label_column], errors="raise").to_numpy(dtype=np.int64)
    if pixels.min() < 0 or pixels.max() > 255:
        raise ValueError("MNIST pixels must be between 0 and 255")
    images = pixels.reshape(-1, 1, IMAGE_SIZE[0], IMAGE_SIZE[1]) / 255.0
    tensor = torch.from_numpy(images).float()
    tensor = (tensor - MNIST_MEAN) / MNIST_STD
    return tensor, torch.from_numpy(labels)


def build_model() -> nn.Module:
    """Build an eager CNN with a TorchScript-compatible forward pass."""
    return nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(32 * 7 * 7, 10),
    )


def download_dataset(archive_path: Path) -> Path:
    """Download the public Kaggle archive without requiring credentials."""
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    if not archive_path.exists():
        print(f"downloading={KAGGLE_URL}")
        urllib.request.urlretrieve(KAGGLE_URL, archive_path)
    return archive_path


def extract_csv(archive_path: Path, output_dir: Path, filename: str) -> Path:
    """Extract one known CSV member to a controlled local directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / filename
    if destination.exists():
        return destination
    with zipfile.ZipFile(archive_path) as archive:
        member = next(
            (name for name in archive.namelist() if Path(name).name == filename),
            None,
        )
        if member is None:
            raise FileNotFoundError(f"{filename} was not found in {archive_path}")
        destination.write_bytes(archive.read(member))
    return destination


def _write_canonical_csv(
    source_csv: Path, destination: Path, limit_per_class: int
) -> None:
    frame = _read_frame(source_csv, limit_per_class=limit_per_class)
    label_column = _label_column(frame)
    pixels = frame.drop(columns=[label_column])
    canonical = pixels.copy()
    canonical["label"] = frame[label_column].to_numpy()
    canonical.to_csv(destination, index=False)


def _write_fixture(source_csv: Path, destination: Path, label: int) -> None:
    frame = _read_frame(source_csv)
    label_column = _label_column(frame)
    row = frame.loc[pd.to_numeric(frame[label_column]) == label].iloc[0]
    pixels = row.drop(labels=[label_column]).to_numpy(dtype=np.uint8)
    Image.fromarray(pixels.reshape(IMAGE_SIZE), mode="L").save(destination)


def train(
    output_dir: Path,
    train_csv: Path,
    test_csv: Path,
    train_per_class: int,
    test_per_class: int,
    epochs: int = 5,
) -> Path:
    """Train, evaluate, and save the demo TorchScript model."""
    torch.manual_seed(20260915)
    np.random.seed(20260915)
    train_images, train_labels = read_kaggle_mnist(train_csv, train_per_class)
    test_images, test_labels = read_kaggle_mnist(test_csv, test_per_class)
    model = build_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    batches = DataLoader(
        TensorDataset(train_images, train_labels),
        batch_size=128,
        shuffle=True,
    )
    model.train()
    for epoch in range(epochs):
        for batch_images, batch_labels in batches:
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(batch_images), batch_labels)
            loss.backward()
            optimizer.step()
        print(f"epoch={epoch + 1}/{epochs} loss={loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        predictions = model(test_images).argmax(dim=1)
    accuracy = float((predictions == test_labels).float().mean())
    model_path = output_dir / "mnist_kaggle_eager_cnn.pt"
    torch.jit.script(model).save(str(model_path))
    canonical_path = output_dir / "mnist_train_canonical.csv"
    _write_canonical_csv(train_csv, canonical_path, train_per_class)
    fixture_one = output_dir / "mnist_digit_1.png"
    fixture_nine = output_dir / "mnist_digit_9.png"
    _write_fixture(test_csv, fixture_one, 1)
    _write_fixture(test_csv, fixture_nine, 9)
    print(f"dataset=Kaggle MNIST in CSV ({KAGGLE_URL})")
    print(f"train_samples={len(train_labels)} test_samples={len(test_labels)}")
    print(f"test_accuracy={accuracy:.4f}")
    print(f"model={model_path}")
    print(f"training_data={canonical_path}")
    print(f"fixture_1={fixture_one}")
    print(f"fixture_9={fixture_nine}")
    return model_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent)
    parser.add_argument("--train-per-class", type=int, default=500)
    parser.add_argument("--test-per-class", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    archive_path = args.archive or output_dir / "mnist-in-csv.zip"
    archive_path = download_dataset(archive_path.resolve())
    source_dir = output_dir / "source"
    train_csv = extract_csv(archive_path, source_dir, "mnist_train.csv")
    test_csv = extract_csv(archive_path, source_dir, "mnist_test.csv")
    train(
        output_dir,
        train_csv,
        test_csv,
        train_per_class=args.train_per_class,
        test_per_class=args.test_per_class,
        epochs=args.epochs,
    )


if __name__ == "__main__":
    main()
