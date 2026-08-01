from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import pickle
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = REPOSITORY_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from src.models.text import TextClassificationPipeline  # noqa: E402
from src.xai.test_models import TinyCNN  # noqa: E402


@dataclass(frozen=True)
class FixtureManifest:
    seed: int
    predictions: dict[str, Any]
    metadata: dict[str, Any]
    package_versions: dict[str, str]
    artifact_sha256: dict[str, str]
    tabular_training_sha256: str
    text_training_sha256: str
    bright_image_sha256: str
    dark_image_sha256: str

    def logical_manifest(self) -> dict[str, Any]:
        """Return stable fixture semantics, excluding serialized model bytes."""
        public_hashes = {
            name: digest
            for name, digest in self.artifact_sha256.items()
            if not name.endswith(".pkl")
        }
        return {
            "seed": self.seed,
            "predictions": self.predictions,
            "metadata": self.metadata,
            "package_versions": self.package_versions,
            "artifact_sha256": public_hashes,
        }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_csv(path: Path, rows: list[list[Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerows(rows)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _metadata() -> dict[str, dict[str, Any]]:
    return {
        "heart-risk": {
            "name": "Deterministic Heart Risk",
            "description": "Synthetic tabular fixture for heart-risk explanations.",
            "algorithm": "DecisionTreeClassifier",
            "training_notes": "Seeded evaluation fixture; not for clinical use.",
            "dataset": {
                "name": "SIMXAI Synthetic Heart Risk",
                "description": "Small numeric dataset with an explicit binary target.",
                "n_samples": 12,
                "feature_specs": [
                    {"name": "age", "dtype": "int", "min_value": 29, "max_value": 72},
                    {"name": "blood_pressure", "dtype": "int", "min_value": 108, "max_value": 168},
                    {"name": "cholesterol", "dtype": "int", "min_value": 165, "max_value": 310},
                    {"name": "smoker", "dtype": "int", "min_value": 0, "max_value": 1},
                ],
                "target_classes": ["low", "high"],
                "target_description": "Synthetic heart-risk class.",
            },
        },
        "sentiment": {
            "name": "Deterministic Review Sentiment",
            "description": "Synthetic text fixture for sentiment explanations.",
            "algorithm": "TF-IDF LogisticRegression",
            "training_notes": "Seeded balanced evaluation fixture.",
            "dataset": {
                "name": "SIMXAI Synthetic Reviews",
                "description": "Short positive and negative product-review sentences.",
                "n_samples": 10,
                "feature_specs": [{"name": "text", "dtype": "text"}],
                "target_classes": ["negative", "positive"],
                "target_description": "Review sentiment.",
            },
        },
        "tiny-image": {
            "name": "Deterministic Brightness Image Classifier",
            "description": "Tiny seeded CNN fixture for image explanation paths.",
            "algorithm": "TinyCNN",
            "training_notes": "Untrained fixed seeded weights for evaluation only.",
            "dataset": {
                "name": "SIMXAI Synthetic Squares",
                "description": "Deterministic 32 by 32 RGB bright and dark square images.",
                "n_samples": 2,
                "feature_specs": [{"name": "image", "dtype": "image"}],
                "target_classes": ["class-0", "class-1", "class-2"],
                "target_description": "Synthetic image class.",
            },
        },
    }


def build_fixtures(output_dir: Path, seed: int = 20260731) -> FixtureManifest:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    tabular_rows = [
        ["age", "blood_pressure", "cholesterol", "smoker", "target"],
        [29, 110, 170, 0, "low"], [35, 118, 185, 0, "low"],
        [41, 122, 205, 0, "low"], [46, 128, 210, 0, "low"],
        [50, 135, 220, 0, "low"], [54, 138, 230, 1, "high"],
        [58, 145, 245, 1, "high"], [61, 150, 260, 1, "high"],
        [65, 155, 275, 1, "high"], [68, 160, 290, 1, "high"],
        [72, 168, 310, 1, "high"], [44, 108, 165, 1, "low"],
    ]
    tabular_csv = output_dir / "heart-risk-training.csv"
    _write_csv(tabular_csv, tabular_rows)
    tabular_x = np.asarray([row[:4] for row in tabular_rows[1:]], dtype=float)
    tabular_y = np.asarray([row[4] for row in tabular_rows[1:]])
    tabular_model = DecisionTreeClassifier(max_depth=3, random_state=seed)
    tabular_model.fit(tabular_x, tabular_y)
    with (output_dir / "heart-risk.pkl").open("wb") as handle:
        pickle.dump(tabular_model, handle, protocol=pickle.HIGHEST_PROTOCOL)

    text_rows = [
        ["text", "target"],
        ["excellent quality and wonderful service", "positive"],
        ["really good and easy to use", "positive"],
        ["fast delivery and great product", "positive"],
        ["happy with this reliable purchase", "positive"],
        ["pleasant experience and useful item", "positive"],
        ["terrible quality and awful service", "negative"],
        ["really bad and difficult to use", "negative"],
        ["slow delivery and broken product", "negative"],
        ["unhappy with this unreliable purchase", "negative"],
        ["frustrating experience and useless item", "negative"],
    ]
    text_csv = output_dir / "sentiment-training.csv"
    _write_csv(text_csv, text_rows)
    text_model = TextClassificationPipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2))),
        ("classifier", LogisticRegression(random_state=seed, solver="liblinear")),
    ])
    text_model.fit([row[0] for row in text_rows[1:]], [row[1] for row in text_rows[1:]])
    with (output_dir / "sentiment.pkl").open("wb") as handle:
        pickle.dump(text_model, handle, protocol=pickle.HIGHEST_PROTOCOL)

    image_model = TinyCNN(n_classes=3)
    image_model.eval()
    with (output_dir / "tiny-image.pkl").open("wb") as handle:
        pickle.dump(image_model, handle, protocol=pickle.HIGHEST_PROTOCOL)
    bright_array = np.full((32, 32, 3), 240, dtype=np.uint8)
    dark_array = np.full((32, 32, 3), 15, dtype=np.uint8)
    Image.fromarray(bright_array, mode="RGB").save(output_dir / "bright-square.png")
    Image.fromarray(dark_array, mode="RGB").save(output_dir / "dark-square.png")

    metadata = _metadata()
    for model_name, model_metadata in metadata.items():
        _write_json(output_dir / f"{model_name}-metadata.json", model_metadata)

    with torch.no_grad():
        image_inputs = torch.stack([
            torch.full((3, 32, 32), 240 / 255, dtype=torch.float32),
            torch.full((3, 32, 32), 15 / 255, dtype=torch.float32),
        ])
        image_predictions = image_model(image_inputs).argmax(dim=1).tolist()

    artifact_paths = sorted(path for path in output_dir.iterdir() if path.name != "manifest.json")
    artifact_hashes = {path.name: _sha256(path) for path in artifact_paths}
    manifest = FixtureManifest(
        seed=seed,
        predictions={
            "tabular": tabular_model.predict([[52, 140, 235, 1], [32, 112, 175, 0]]).tolist(),
            "text": text_model.predict(["great reliable product", "awful broken item"]).tolist(),
            "image": image_predictions,
        },
        metadata=metadata,
        package_versions={
            name: importlib.metadata.version(name)
            for name in ("numpy", "pillow", "scikit-learn", "torch")
        },
        artifact_sha256=artifact_hashes,
        tabular_training_sha256=artifact_hashes["heart-risk-training.csv"],
        text_training_sha256=artifact_hashes["sentiment-training.csv"],
        bright_image_sha256=artifact_hashes["bright-square.png"],
        dark_image_sha256=artifact_hashes["dark-square.png"],
    )
    _write_json(output_dir / "manifest.json", asdict(manifest))
    return manifest


if __name__ == "__main__":
    default_output = REPOSITORY_ROOT / "evaluation" / ".generated" / "fixtures"
    built = build_fixtures(default_output)
    print(json.dumps(built.logical_manifest(), indent=2, sort_keys=True))
