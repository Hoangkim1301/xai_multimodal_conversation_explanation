"""Generate a synthetic 1000+ row multimodal dataset for SIMXAI evaluation.

The output is intentionally simple and reproducible:
- tabular features in CSV columns
- a text sample per row
- a generated image file per row, referenced by image_path
- labels for each modality plus one combined label

Usage:
    python -m evaluation.generate_multimodal_dataset
    python -m evaluation.generate_multimodal_dataset --rows 1500 --seed 7
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from pathlib import Path

from PIL import Image, ImageDraw


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = REPO_ROOT / "evaluation" / "generated_datasets" / "multimodal_dataset"

SPAM_WORDS = [
    "winner",
    "claim",
    "prize",
    "urgent",
    "free",
    "cash",
    "bonus",
    "limited",
]
NORMAL_WORDS = [
    "meeting",
    "lunch",
    "project",
    "family",
    "invoice",
    "schedule",
    "coffee",
    "tomorrow",
]


def _risk_label(row: dict[str, float | int]) -> int:
    score = (
        0.045 * float(row["age"])
        + 0.055 * float(row["glucose"])
        + 0.08 * float(row["bmi"])
        + 0.7 * int(row["smoker"])
        + 0.55 * int(row["family_history"])
        - 11.5
    )
    return int(score > 0)


def _make_text(rng: random.Random, label: int) -> str:
    words = SPAM_WORDS if label else NORMAL_WORDS
    filler = NORMAL_WORDS if label else SPAM_WORDS
    selected = rng.sample(words, 4) + rng.sample(filler, 2)
    rng.shuffle(selected)
    if label:
        templates = [
            "URGENT: {words}. Reply now to claim your reward.",
            "You are selected: {words}. Call today.",
            "Limited offer: {words}. Do not miss this.",
        ]
    else:
        templates = [
            "Hi, quick note about {words}. Can we discuss later?",
            "Reminder for {words}. Please confirm when free.",
            "Following up on {words}. Thanks.",
        ]
    return rng.choice(templates).format(words=" ".join(selected))


def _draw_image(path: Path, rng: random.Random, label: int) -> None:
    size = 64
    background = (245, 247, 250) if label == 0 else (252, 238, 232)
    image = Image.new("RGB", (size, size), background)
    draw = ImageDraw.Draw(image)

    if label == 0:
        color = (35, 120, 210)
        for _ in range(3):
            x0 = rng.randint(6, 38)
            y0 = rng.randint(6, 38)
            side = rng.randint(12, 22)
            draw.rectangle((x0, y0, x0 + side, y0 + side), outline=color, width=3)
    else:
        color = (210, 65, 55)
        for _ in range(3):
            x0 = rng.randint(8, 44)
            y0 = rng.randint(8, 44)
            radius = rng.randint(6, 12)
            draw.ellipse((x0 - radius, y0 - radius, x0 + radius, y0 + radius), outline=color, width=3)

    image.save(path)


def generate_dataset(rows: int, output_dir: Path, seed: int, clean: bool) -> None:
    if rows < 1000:
        raise ValueError("--rows must be at least 1000")

    if clean and output_dir.exists():
        resolved = output_dir.resolve()
        expected_parent = (REPO_ROOT / "evaluation" / "generated_datasets").resolve()
        if expected_parent not in resolved.parents:
            raise ValueError(f"Refusing to clean outside evaluation/generated_datasets: {resolved}")
        shutil.rmtree(output_dir)

    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    multimodal_rows = []

    for index in range(rows):
        tabular = {
            "age": rng.randint(18, 85),
            "glucose": rng.randint(70, 210),
            "blood_pressure": rng.randint(55, 125),
            "bmi": round(rng.uniform(18.0, 45.0), 1),
            "cholesterol": rng.randint(130, 310),
            "exercise_hours_week": round(rng.uniform(0.0, 12.0), 1),
            "smoker": rng.randint(0, 1),
            "family_history": rng.randint(0, 1),
        }
        tabular_label = _risk_label(tabular)
        text_label = int(rng.random() < (0.72 if tabular_label else 0.28))
        image_label = int(rng.random() < (0.68 if tabular_label else 0.32))
        combined_label = int((tabular_label + text_label + image_label) >= 2)

        image_name = f"sample_{index:05d}.png"
        _draw_image(images_dir / image_name, rng, image_label)

        multimodal_rows.append(
            {
                "sample_id": f"mm_{index:05d}",
                **tabular,
                "text": _make_text(rng, text_label),
                "image_path": f"images/{image_name}",
                "tabular_label": tabular_label,
                "text_label": text_label,
                "image_label": image_label,
                "combined_label": combined_label,
            }
        )

    _write_csv(output_dir / "multimodal_dataset.csv", multimodal_rows)
    _write_csv(
        output_dir / "tabular_dataset.csv",
        [{k: v for k, v in row.items() if k not in {"text", "image_path", "text_label", "image_label"}} for row in multimodal_rows],
    )
    _write_csv(
        output_dir / "text_dataset.csv",
        [{"sample_id": row["sample_id"], "text": row["text"], "label": row["text_label"]} for row in multimodal_rows],
    )
    _write_csv(
        output_dir / "image_dataset.csv",
        [{"sample_id": row["sample_id"], "image_path": row["image_path"], "label": row["image_label"]} for row in multimodal_rows],
    )

    metadata = {
        "name": "Synthetic Multimodal XAI Dataset",
        "description": "Generated dataset with tabular, text, and image inputs for evaluating multimodal XAI workflows.",
        "n_samples": rows,
        "seed": seed,
        "files": {
            "combined": "multimodal_dataset.csv",
            "tabular": "tabular_dataset.csv",
            "text": "text_dataset.csv",
            "image": "image_dataset.csv",
            "images_dir": "images/",
        },
        "columns": list(multimodal_rows[0].keys()),
        "labels": {
            "tabular_label": "Risk class from structured health-like features.",
            "text_label": "Message class: 0=normal, 1=spam-like.",
            "image_label": "Image class: 0=blue square pattern, 1=red circle pattern.",
            "combined_label": "Majority vote across tabular, text, and image labels.",
        },
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic multimodal dataset.")
    parser.add_argument("--rows", type=int, default=1200, help="Number of rows to generate; must be >= 1000.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible output.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--no-clean", action="store_true", help="Do not delete previous generated output first.")
    args = parser.parse_args()

    generate_dataset(rows=args.rows, output_dir=args.output_dir, seed=args.seed, clean=not args.no_clean)
    print(f"Generated {args.rows} rows in {args.output_dir}")
    print(f"Combined CSV: {args.output_dir / 'multimodal_dataset.csv'}")
    print(f"Images:       {args.output_dir / 'images'}")


if __name__ == "__main__":
    main()
