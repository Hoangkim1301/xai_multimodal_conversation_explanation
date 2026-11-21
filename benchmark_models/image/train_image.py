"""Reproduce the four benchmark image models in benchmark_models/image/.

For each dataset this script:
  1. loads the dataset from benchmark_models/image/_raw/ (downloads GTSRB via torchvision),
  2. letterboxes every image to the model input size with the same arithmetic as
     backend/src/models/instance_store.load_tensor_with_info (aspect-preserving,
     centred, zero padding, bilinear resize),
  3. computes per-channel normalization statistics on the training split,
  4. trains a small 3-block CNN on CPU,
  5. writes <slug>/model.pt (torch.jit.script), <slug>/card.json, <slug>/sample_images/,
     and <slug>/train_report.json (epoch logs, accuracy, timings, verification),
  6. verifies the artifact through the repo's own loader code path
     (loader._deserialize_model + instance_store.load_tensor_with_info).

Usage (from the repository root):
    .venv\\Scripts\\python.exe -I benchmark_models\\image\\train_image.py
    .venv\\Scripts\\python.exe -I benchmark_models\\image\\train_image.py --only eurosat --epochs 5

Raw datasets are downloaded by hand (see DATASETS below) into _raw/; GTSRB is fetched by
torchvision into _raw/gtsrb/. Nothing is written outside benchmark_models/image/.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import statistics
import sys
import time
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

HERE = Path(__file__).resolve().parent
RAW = HERE / "_raw"
REPO = HERE.parents[1]
BACKEND = REPO / "backend"
SEED = 20260915
TORCH_THREADS = 8  # 8 physical cores on the training machine (16 logical); 8 was fastest

# ---------------------------------------------------------------------------
# Dataset registry
# ---------------------------------------------------------------------------

BLOOD_CLASSES = [
    "basophil",
    "eosinophil",
    "erythroblast",
    "immature granulocytes",
    "lymphocyte",
    "monocyte",
    "neutrophil",
    "platelet",
]

# Standard GTSRB class table (torchvision ships no class names; this list is written from the
# published GTSRB class definitions and is not read from the archive).
GTSRB_CLASSES = [
    "speed limit 20 km/h",
    "speed limit 30 km/h",
    "speed limit 50 km/h",
    "speed limit 60 km/h",
    "speed limit 70 km/h",
    "speed limit 80 km/h",
    "end of speed limit 80 km/h",
    "speed limit 100 km/h",
    "speed limit 120 km/h",
    "no passing",
    "no passing for vehicles over 3.5 t",
    "right-of-way at next intersection",
    "priority road",
    "yield",
    "stop",
    "no vehicles",
    "vehicles over 3.5 t prohibited",
    "no entry",
    "general caution",
    "dangerous curve left",
    "dangerous curve right",
    "double curve",
    "bumpy road",
    "slippery road",
    "road narrows on the right",
    "road work",
    "traffic signals",
    "pedestrians",
    "children crossing",
    "bicycles crossing",
    "beware of ice or snow",
    "wild animals crossing",
    "end of all speed and passing limits",
    "turn right ahead",
    "turn left ahead",
    "ahead only",
    "go straight or right",
    "go straight or left",
    "keep right",
    "keep left",
    "roundabout mandatory",
    "end of no passing",
    "end of no passing for vehicles over 3.5 t",
]

DATASETS: dict[str, dict[str, Any]] = {
    "bloodmnist": {
        "name": "BloodMNIST (MedMNIST+, 28x28 RGB)",
        "url": "https://zenodo.org/records/10519652/files/bloodmnist.npz",
        "record_url": "https://zenodo.org/records/10519652",
        "license": "CC BY 4.0",
        "size": (28, 28),
        "epochs": 15,
        "convs_per_block": 2,
        "lr": 3e-3,
        "batch": 256,
        "description": (
            "A small three-block CNN that classifies 28x28 RGB microscopy images of blood cells "
            "into 8 classes from the BloodMNIST benchmark. Trained on the official train split "
            "and evaluated on the official test split."
        ),
    },
    "eurosat-rgb": {
        "name": "EuroSAT RGB (Sentinel-2, 64x64 native)",
        "url": "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1",
        "record_url": "https://zenodo.org/records/7711810",
        "license": "MIT",
        "size": (32, 32),
        "epochs": 10,
        "convs_per_block": 2,
        "lr": 3e-3,
        "batch": 256,
        "description": (
            "A small three-block CNN that classifies Sentinel-2 RGB satellite image patches into "
            "10 land-use and land-cover classes. The 64x64 native patches are downscaled to 32x32."
        ),
    },
    "gtsrb": {
        "name": "GTSRB (German Traffic Sign Recognition Benchmark)",
        "url": "torchvision datasets.GTSRB (sid.erda.dk archives, via torchvision)",
        "record_url": "https://benchmark.ini.rub.de/gtsrb_news.html",
        "license": "research use; no license file in the torchvision archive (verify upstream)",
        "size": (32, 32),
        "epochs": 12,
        "convs_per_block": 1,
        "lr": 3e-3,
        "batch": 256,
        "description": (
            "A small three-block CNN that classifies whole German traffic-sign frames into 43 "
            "classes. Frames are letterboxed to 32x32 without cropping to the sign region, which "
            "matches how uploaded images are preprocessed by the application."
        ),
    },
    "clothing-small": {
        "name": "Clothing Dataset Small (alexeygrigorev)",
        "url": "https://github.com/alexeygrigorev/clothing-dataset-small/archive/refs/heads/master.zip",
        "record_url": "https://github.com/alexeygrigorev/clothing-dataset-small",
        "license": "CC0 1.0",
        "size": (48, 48),
        "epochs": 30,
        "convs_per_block": 2,
        "lr": 3e-3,
        "batch": 128,
        "description": (
            "A small three-block CNN that classifies photographs of clothing items into 10 "
            "categories (dress, hat, longsleeve, outwear, pants, shirt, shoes, shorts, skirt, "
            "t-shirt). Images are letterboxed to 48x48."
        ),
    },
}

# ---------------------------------------------------------------------------
# Preprocessing (mirrors backend/src/models/instance_store.load_tensor_with_info)
# ---------------------------------------------------------------------------


def letterbox(img: Image.Image, height: int, width: int, pad_value: float = 0.0) -> np.ndarray:
    """Aspect-preserving letterbox to (height, width); returns HWC uint8 RGB."""
    img = img.convert("RGB")
    original_width, original_height = img.size
    scale = min(width / original_width, height / original_height)
    content_width = max(1, round(original_width * scale))
    content_height = max(1, round(original_height * scale))
    left = (width - content_width) // 2
    top = (height - content_height) // 2
    resized = img.resize((content_width, content_height), Image.Resampling.BILINEAR)
    pad_byte = round(pad_value * 255)
    canvas = Image.new("RGB", (width, height), color=(pad_byte, pad_byte, pad_byte))
    canvas.paste(resized, (left, top))
    return np.asarray(canvas, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Dataset loaders. Each returns (classes, splits, open_fn) where splits maps a split
# name to a list of (key, label) and open_fn(key) returns the native PIL image.
# ---------------------------------------------------------------------------


def load_bloodmnist() -> tuple[list[str], dict, Callable[[Any], Image.Image]]:
    path = RAW / "bloodmnist" / "bloodmnist.npz"
    if not path.exists():
        download(DATASETS["bloodmnist"]["url"], path)
    arrays = np.load(path)
    images = {s: arrays[f"{s}_images"] for s in ("train", "val", "test")}
    labels = {s: arrays[f"{s}_labels"].ravel().astype(int) for s in ("train", "val", "test")}
    splits = {
        "train": [(("train", i), int(labels["train"][i])) for i in range(len(labels["train"]))],
        "val": [(("val", i), int(labels["val"][i])) for i in range(len(labels["val"]))],
        "test": [(("test", i), int(labels["test"][i])) for i in range(len(labels["test"]))],
    }

    def open_fn(key: Any) -> Image.Image:
        split, i = key
        return Image.fromarray(images[split][i])

    return BLOOD_CLASSES, splits, open_fn


def load_eurosat() -> tuple[list[str], dict, Callable[[Any], Image.Image]]:
    path = RAW / "eurosat" / "EuroSAT_RGB.zip"
    if not path.exists():
        download(DATASETS["eurosat-rgb"]["url"], path)
    zf = zipfile.ZipFile(path)
    per_class: dict[str, list[str]] = defaultdict(list)
    for name in sorted(zf.namelist()):
        parts = name.split("/")
        if len(parts) == 3 and parts[2].lower().endswith((".jpg", ".jpeg", ".png")):
            per_class[parts[1]].append(name)
    classes = sorted(per_class)
    # EuroSAT has no official split: stratified 80/20 with a fixed seed.
    rng = np.random.default_rng(SEED)
    train, test = [], []
    for label, cls in enumerate(classes):
        names = per_class[cls]
        order = rng.permutation(len(names))
        cut = int(round(0.8 * len(names)))
        train += [(names[i], label) for i in order[:cut]]
        test += [(names[i], label) for i in order[cut:]]

    def open_fn(key: str) -> Image.Image:
        return Image.open(io.BytesIO(zf.read(key))).convert("RGB")

    return classes, {"train": train, "test": test}, open_fn


def load_clothing() -> tuple[list[str], dict, Callable[[Any], Image.Image]]:
    path = RAW / "clothing" / "clothing-dataset-small.zip"
    if not path.exists():
        download(DATASETS["clothing-small"]["url"], path)
    zf = zipfile.ZipFile(path)
    root = "clothing-dataset-small-master/"
    per_split: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for name in sorted(zf.namelist()):
        if not name.startswith(root):
            continue
        parts = name[len(root) :].split("/")
        if len(parts) == 3 and parts[0] in ("train", "validation", "test"):
            if parts[2].lower().endswith((".jpg", ".jpeg", ".png")):
                per_split[parts[0]].append((name, parts[1]))
    classes = sorted({cls for items in per_split.values() for _, cls in items})
    index = {cls: i for i, cls in enumerate(classes)}
    splits = {
        "train": [(name, index[cls]) for name, cls in per_split["train"]],
        "val": [(name, index[cls]) for name, cls in per_split["validation"]],
        "test": [(name, index[cls]) for name, cls in per_split["test"]],
    }

    def open_fn(key: str) -> Image.Image:
        return Image.open(io.BytesIO(zf.read(key))).convert("RGB")

    return classes, splits, open_fn


def load_gtsrb() -> tuple[list[str], dict, Callable[[Any], Image.Image]]:
    import torchvision.datasets as tvd

    root = RAW / "gtsrb"
    root.mkdir(parents=True, exist_ok=True)
    train_ds = tvd.GTSRB(root=str(root), split="train", download=True)
    test_ds = tvd.GTSRB(root=str(root), split="test", download=True)
    splits = {
        "train": [(("train", i), int(label)) for i, (_, label) in enumerate(train_ds._samples)],
        "test": [(("test", i), int(label)) for i, (_, label) in enumerate(test_ds._samples)],
    }

    def open_fn(key: Any) -> Image.Image:
        split, i = key
        ds = train_ds if split == "train" else test_ds
        return Image.open(ds._samples[i][0]).convert("RGB")

    return GTSRB_CLASSES, splits, open_fn


LOADERS: dict[str, Callable[[], tuple[list[str], dict, Callable[[Any], Image.Image]]]] = {
    "bloodmnist": load_bloodmnist,
    "eurosat-rgb": load_eurosat,
    "gtsrb": load_gtsrb,
    "clothing-small": load_clothing,
}


def download(url: str, dest: Path) -> None:
    """Download a raw archive into _raw/ (only used when the file is missing)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url} -> {dest}", flush=True)
    urllib.request.urlretrieve(url, dest)  # noqa: S310 - fixed dataset URLs from DATASETS


def materialize(
    items: list[tuple[Any, int]],
    open_fn: Callable[[Any], Image.Image],
    size: tuple[int, int],
    cache_path: Path | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Letterbox a split into an NHWC uint8 array (cached under _raw/ for reruns)."""
    if cache_path is not None and cache_path.exists():
        cached = np.load(cache_path)
        return cached["x"], cached["y"]
    xs = np.empty((len(items), size[0], size[1], 3), dtype=np.uint8)
    ys = np.empty(len(items), dtype=np.int64)
    for i, (key, label) in enumerate(items):
        xs[i] = letterbox(open_fn(key), size[0], size[1])
        ys[i] = label
        if (i + 1) % 5000 == 0:
            print(f"    letterboxed {i + 1}/{len(items)}", flush=True)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, x=xs, y=ys)
    return xs, ys


def channel_stats(xs: np.ndarray) -> tuple[list[float], list[float]]:
    """Per-channel mean and std of [0,1]-scaled pixels over an NHWC uint8 array."""
    total = np.zeros(3, dtype=np.float64)
    total_sq = np.zeros(3, dtype=np.float64)
    count = 0
    for start in range(0, len(xs), 2048):
        chunk = xs[start : start + 2048].reshape(-1, 3).astype(np.float64) / 255.0
        total += chunk.sum(axis=0)
        total_sq += (chunk**2).sum(axis=0)
        count += chunk.shape[0]
    mean = total / count
    std = np.sqrt(np.maximum(total_sq / count - mean**2, 1e-12))
    return [round(float(v), 4) for v in mean], [round(float(v), 4) for v in std]


# ---------------------------------------------------------------------------
# Model and training
# ---------------------------------------------------------------------------


def build_cnn(num_classes: int, convs_per_block: int) -> nn.Sequential:
    """Three conv blocks (BN + ReLU + max-pool) and a linear head. TorchScript-friendly."""
    layers: list[nn.Module] = []
    widths = [32, 64, 128]
    in_ch = 3
    for width in widths:
        for _ in range(convs_per_block):
            layers += [
                nn.Conv2d(in_ch, width, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(),
            ]
            in_ch = width
        layers.append(nn.MaxPool2d(2))
    layers += [
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Dropout(0.3),
        nn.Linear(in_ch, num_classes),
    ]
    return nn.Sequential(*layers)


def to_input(xs_uint8: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """NHWC uint8 batch -> normalized NCHW float, exactly as the repo applies it at inference."""
    x = xs_uint8.permute(0, 3, 1, 2).float() / 255.0
    return (x - mean) / std


@torch.no_grad()
def accuracy(model: nn.Module, xs: torch.Tensor, ys: torch.Tensor, mean, std) -> float:
    model.eval()
    correct = 0
    for start in range(0, len(xs), 512):
        logits = model(to_input(xs[start : start + 512], mean, std))
        correct += (logits.argmax(dim=1) == ys[start : start + 512]).sum().item()
    return correct / len(xs)


def train(
    model: nn.Module,
    xs: torch.Tensor,
    ys: torch.Tensor,
    epochs: int,
    lr: float,
    batch: int,
    mean,
    std,
    eval_sets: dict[str, tuple[torch.Tensor, torch.Tensor]],
) -> list[dict[str, Any]]:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    steps_per_epoch = math.ceil(len(xs) / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=epochs * steps_per_epoch
    )
    gen = torch.Generator().manual_seed(SEED)
    logs: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        started = time.perf_counter()
        order = torch.randperm(len(xs), generator=gen)
        running = 0.0
        for start in range(0, len(xs), batch):
            idx = order[start : start + batch]
            logits = model(to_input(xs[idx], mean, std))
            loss = F.cross_entropy(logits, ys[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            running += loss.item() * len(idx)
        entry: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": round(running / len(xs), 4),
            "seconds": round(time.perf_counter() - started, 1),
        }
        # Report eval accuracies for monitoring only. The final-epoch model is kept; there is
        # no checkpoint selection on any evaluation split.
        for name, (ex, ey) in eval_sets.items():
            entry[f"{name}_acc"] = round(accuracy(model, ex, ey, mean, std), 4)
        logs.append(entry)
        print(f"  epoch {epoch}/{epochs} {entry}", flush=True)
    return logs


# ---------------------------------------------------------------------------
# Saving, sample images, verification and timing
# ---------------------------------------------------------------------------


def safe_name(label: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "-" else "_" for ch in label.lower())
    return "_".join(part for part in cleaned.split("_") if part)


def save_samples(
    out_dir: Path,
    classes: list[str],
    test_items: list[tuple[Any, int]],
    open_fn: Callable[[Any], Image.Image],
) -> list[dict[str, Any]]:
    """Save 6 native-resolution test images from 6 distinct classes as <class>_<n>.png."""
    rng = np.random.default_rng(SEED)
    present = sorted({label for _, label in test_items})
    chosen_classes = sorted(rng.choice(present, size=min(6, len(present)), replace=False).tolist())
    samples = []
    sample_dir = out_dir / "sample_images"
    sample_dir.mkdir(parents=True, exist_ok=True)
    for n, label in enumerate(chosen_classes, start=1):
        key = next(k for k, lab in test_items if lab == label)
        img = open_fn(key).convert("RGB")
        filename = f"{safe_name(classes[label])}_{n}.png"
        img.save(sample_dir / filename, format="PNG")
        samples.append(
            {
                "file": f"sample_images/{filename}",
                "label": label,
                "class": classes[label],
                "native_size": list(img.size),
            }
        )
    return samples


def time_call(fn: Callable[[], Any], warmup: int, repeats: int) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        started = time.perf_counter()
        fn()
        times.append((time.perf_counter() - started) * 1000.0)
    return {
        "median_ms": round(statistics.median(times), 2),
        "min_ms": round(min(times), 2),
        "repeats": repeats,
    }


def verify_with_repo(
    model_path: Path, card: dict[str, Any], samples: list[dict[str, Any]], out_dir: Path
) -> dict[str, Any]:
    """Load the artifact through the repo's loader and preprocessing, then classify samples."""
    sys.path.insert(0, str(BACKEND))
    from src.models import instance_store, loader  # noqa: PLC0415 - needs backend on sys.path

    model = loader._deserialize_model(model_path)
    first_conv_channels = loader._first_conv_in_channels(model)

    class _Record:
        instance_type = "image"

        def __init__(self, path: Path) -> None:
            self.path = path

    records: dict[str, _Record] = {}
    original_get = instance_store.get

    def fake_get(instance_id: str):  # noqa: ANN202
        return records.get(instance_id)

    instance_store.get = fake_get  # type: ignore[assignment]
    results = []
    try:
        for i, sample in enumerate(samples):
            instance_id = f"verify-{i}"
            records[instance_id] = _Record(out_dir / sample["file"])
            loaded = instance_store.load_tensor_with_info(
                instance_id, preprocessing=card["image_preprocessing"]
            )
            tensor, info = loaded
            with torch.no_grad():
                logits = model(tensor)
            pred = int(logits.argmax(dim=1).item())
            results.append(
                {
                    "file": sample["file"],
                    "true_class": sample["class"],
                    "predicted_class": card["class_labels"][pred],
                    "correct": pred == sample["label"],
                    "input_shape": list(tensor.shape),
                    "resize_applied": info.resize_applied,
                    "padding": info.padding,
                }
            )
    finally:
        instance_store.get = original_get  # type: ignore[assignment]

    return {
        "loader_deserialize_ok": True,
        "model_type": type(model).__name__,
        "first_conv_in_channels": first_conv_channels,
        "samples_correct": sum(r["correct"] for r in results),
        "samples_total": len(results),
        "samples": results,
        "model": model,
    }


def timing_report(scripted: nn.Module, eager: nn.Module, sample_tensor: torch.Tensor) -> dict:
    scripted.eval()
    eager.eval()
    with torch.inference_mode():
        forward = time_call(lambda: scripted(sample_tensor), warmup=5, repeats=50)

    def scripted_input_grad() -> None:
        x = sample_tensor.clone().requires_grad_(True)
        logits = scripted(x)
        logits[0, int(logits.argmax(dim=1).item())].backward()

    input_grad = time_call(scripted_input_grad, warmup=3, repeats=20)

    last_conv = [m for m in eager.modules() if isinstance(m, nn.Conv2d)][-1]
    captured: dict[str, torch.Tensor] = {}

    def forward_hook(_module, _inp, out):  # noqa: ANN001, ANN202
        captured["act"] = out
        out.register_hook(lambda grad: captured.__setitem__("grad", grad))

    handle = last_conv.register_forward_hook(forward_hook)

    def gradcam_step() -> None:
        eager.zero_grad(set_to_none=True)
        logits = eager(sample_tensor)
        target = int(logits.argmax(dim=1).item())
        logits[0, target].backward()
        weights = captured["grad"].mean(dim=(2, 3), keepdim=True)
        _cam = F.relu((weights * captured["act"]).sum(dim=1))

    gradcam = time_call(gradcam_step, warmup=3, repeats=20)
    handle.remove()
    return {
        "forward_scripted_batch1": forward,
        "backward_input_gradient_scripted_batch1": input_grad,
        "gradcam_style_backward_eager_batch1": gradcam,
    }


def build_card(slug: str, cfg: dict, classes: list[str], mean, std, logs, metrics) -> dict:
    height, width = cfg["size"]
    notes = (
        f"Trained from scratch on CPU ({torch.get_num_threads()} torch threads, seed {SEED}). "
        f"Split: {metrics['split_description']}. "
        f"Train images: {metrics['n_train']}. "
        f"Held-out test accuracy after {len(logs)} epochs (final epoch, no checkpoint selection): "
        f"{metrics['test_acc'] * 100:.2f}% on {metrics['n_test']} test images."
    )
    if "val_acc" in metrics:
        notes += (
            f" Validation accuracy: {metrics['val_acc'] * 100:.2f}% on {metrics['n_val']} images."
        )
    notes += (
        f" Optimizer AdamW (lr {cfg['lr']}, weight decay 5e-4), OneCycle schedule, "
        f"batch {cfg['batch']}, no data augmentation, dropout 0.3 before the linear head. "
        f"Inputs are letterboxed to {height}x{width} (pad 0) and normalized with the declared "
        f"mean/std; the TorchScript model takes the normalized NCHW tensor."
    )
    return {
        "name": f"{slug}_cnn",
        "algorithm": "CNN",
        "description": cfg["description"],
        "training_notes": notes,
        "dataset_name": cfg["name"],
        "dataset_url": cfg["url"],
        "license": cfg["license"],
        "class_labels": classes,
        "image_preprocessing": {
            "size": [height, width],
            "color_mode": "rgb",
            "resize_mode": "letterbox",
            "pad_value": 0.0,
            "normalize_mean": mean,
            "normalize_std": std,
        },
    }


def run_one(slug: str, epochs_override: int | None) -> dict[str, Any]:
    cfg = DATASETS[slug]
    out_dir = HERE / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    epochs = epochs_override or cfg["epochs"]
    height, width = cfg["size"]
    print(f"== {slug}: loading", flush=True)
    t0 = time.perf_counter()
    classes, splits, open_fn = LOADERS[slug]()
    print(f"   classes={len(classes)} split sizes={ {k: len(v) for k, v in splits.items()} }")

    cache_dir = RAW / slug / "preprocessed"
    prepared: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for split, items in splits.items():
        print(f"   letterboxing {split} to {height}x{width}", flush=True)
        prepared[split] = materialize(
            items, open_fn, (height, width), cache_dir / f"{split}_{height}x{width}.npz"
        )

    x_train, y_train = prepared["train"]
    mean, std = channel_stats(x_train)
    # to_input() returns NCHW, so the stats broadcast as (1, C, 1, 1).
    mean_t = torch.tensor(mean).view(1, 3, 1, 1)
    std_t = torch.tensor(std).view(1, 3, 1, 1)

    torch.manual_seed(SEED)
    model = build_cnn(len(classes), cfg["convs_per_block"])
    n_params = sum(p.numel() for p in model.parameters())
    print(f"   params={n_params}", flush=True)

    xt = torch.from_numpy(x_train)
    yt = torch.from_numpy(y_train)
    eval_sets = {}
    for split in ("val", "test"):
        if split in prepared:
            ex, ey = prepared[split]
            eval_sets[split] = (torch.from_numpy(ex), torch.from_numpy(ey))

    print(f"   training {epochs} epochs", flush=True)
    t_train = time.perf_counter()
    logs = train(model, xt, yt, epochs, cfg["lr"], cfg["batch"], mean_t, std_t, eval_sets)
    train_seconds = time.perf_counter() - t_train

    metrics: dict[str, Any] = {
        "n_train": len(x_train),
        "n_test": len(prepared["test"][1]),
        "test_acc": accuracy(model, *eval_sets["test"], mean_t, std_t),
    }
    if "val" in eval_sets:
        metrics["n_val"] = len(prepared["val"][1])
        metrics["val_acc"] = accuracy(model, *eval_sets["val"], mean_t, std_t)
    metrics["split_description"] = {
        "bloodmnist": "official MedMNIST train/val/test",
        "eurosat-rgb": "stratified 80/20 split of the 27,000 labeled images (seed)",
        "gtsrb": "official torchvision train/test split (no validation split used)",
        "clothing-small": "official train/validation/test folders",
    }[slug]

    model.eval()
    scripted = torch.jit.script(model)
    model_path = out_dir / "model.pt"
    torch.jit.save(scripted, str(model_path))
    file_mb = model_path.stat().st_size / (1024 * 1024)

    # Round-trip sanity: scripted and eager outputs must agree.
    with torch.no_grad():
        probe = to_input(eval_sets["test"][0][:8], mean_t, std_t)
        max_diff = float((scripted(probe) - model(probe)).abs().max())

    card = build_card(slug, cfg, classes, mean, std, logs, metrics)
    (out_dir / "card.json").write_text(json.dumps(card, indent=2, ensure_ascii=False) + "\n", "utf-8")

    samples = save_samples(out_dir, classes, splits["test"], open_fn)
    verification = verify_with_repo(model_path, card, samples, out_dir)
    repo_model = verification.pop("model")

    # Timing uses the repo-style inference input: one letterboxed, normalized sample.
    sample_path = out_dir / samples[0]["file"]
    tensor, _info = _load_repo_tensor(out_dir, sample_path, card)
    timings = timing_report(repo_model, model, tensor)

    report = {
        "slug": slug,
        "dataset": cfg["name"],
        "classes": len(classes),
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "epochs": epochs,
        "params": n_params,
        "file_mb": round(file_mb, 3),
        "train_seconds": round(train_seconds, 1),
        "total_seconds": round(time.perf_counter() - t0, 1),
        "torch_threads": torch.get_num_threads(),
        "metrics": {k: v for k, v in metrics.items() if k != "split_description"},
        "scripted_vs_eager_max_abs_diff": max_diff,
        "epoch_logs": logs,
        "verification": verification,
        "timings_ms": timings,
    }
    (out_dir / "train_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", "utf-8"
    )
    print(
        f"   done: test_acc={metrics['test_acc']:.4f} file={file_mb:.2f} MB "
        f"repo_load_ok={verification['loader_deserialize_ok']} "
        f"samples={verification['samples_correct']}/{verification['samples_total']}",
        flush=True,
    )
    return report


def _load_repo_tensor(out_dir: Path, sample_path: Path, card: dict[str, Any]):
    sys.path.insert(0, str(BACKEND))
    from src.models import instance_store  # noqa: PLC0415

    class _Record:
        instance_type = "image"
        path = sample_path

    original_get = instance_store.get
    instance_store.get = lambda _id: _Record()  # type: ignore[assignment]
    try:
        return instance_store.load_tensor_with_info("timing", preprocessing=card["image_preprocessing"])
    finally:
        instance_store.get = original_get  # type: ignore[assignment]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="*", choices=sorted(DATASETS), help="models to train")
    parser.add_argument("--epochs", type=int, default=None, help="override epochs for all selected")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(TORCH_THREADS)
    print(f"torch {torch.__version__}, threads={torch.get_num_threads()}", flush=True)

    selected = args.only or list(DATASETS)
    summary = {}
    for slug in selected:
        summary[slug] = run_one(slug, args.epochs)
    print(json.dumps({k: {"test_acc": v["metrics"]["test_acc"], "file_mb": v["file_mb"]} for k, v in summary.items()}, indent=2))


if __name__ == "__main__":
    main()
