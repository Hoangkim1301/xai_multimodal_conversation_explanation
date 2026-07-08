"""Train a lightweight text classifier on the UCI SMS Spam Collection.

Outputs:
    uploads_temp/sms_spam_text/sms_spam_text_classifier.pkl
    uploads_temp/sms_spam_text/sms_spam_training.csv
    uploads_temp/sms_spam_text/upload_metadata.json
"""

from __future__ import annotations

import json
import pickle
import sys
import zipfile
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_ROOT = REPO_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from src.models.text import TextClassificationPipeline

DATASET_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
OUTPUT_DIR = REPO_ROOT / "uploads_temp" / "sms_spam_text"
DATASET_FILENAME = "SMSSpamCollection"
MODEL_FILENAME = "sms_spam_text_classifier.pkl"
CSV_FILENAME = "sms_spam_training.csv"
METADATA_FILENAME = "upload_metadata.json"


@dataclass
class TrainingArtifacts:
    dataframe: pd.DataFrame
    model: TextClassificationPipeline
    metrics: dict[str, float]


class SmsSpamTrainer:
    """Download, train, and persist a ready-to-upload SMS spam classifier."""

    def __init__(self, output_dir: Path = OUTPUT_DIR) -> None:
        self.output_dir = output_dir

    def run(self) -> TrainingArtifacts:
        df = self._load_dataset()
        model, metrics = self._train_model(df)
        self._save_artifacts(df, model)
        self._write_metadata(df)
        return TrainingArtifacts(dataframe=df, model=model, metrics=metrics)

    def _load_dataset(self) -> pd.DataFrame:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with urlopen(DATASET_URL, timeout=60) as response:
            archive_bytes = response.read()

        with zipfile.ZipFile(BytesIO(archive_bytes)) as archive:
            raw = archive.read(DATASET_FILENAME).decode("utf-8")

        rows: list[dict[str, str]] = []
        for line in raw.splitlines():
            if not line.strip():
                continue
            label, text = line.split("\t", 1)
            rows.append({"text": text.strip(), "label": label.strip()})

        df = pd.DataFrame(rows)
        if df.empty:
            raise RuntimeError("The downloaded SMS Spam dataset was empty.")
        return df

    def _train_model(
        self, df: pd.DataFrame
    ) -> tuple[TextClassificationPipeline, dict[str, float]]:
        X_train, X_test, y_train, y_test = train_test_split(
            df["text"],
            df["label"],
            test_size=0.2,
            random_state=42,
            stratify=df["label"],
        )

        model = TextClassificationPipeline(
            [
                (
                    "vec",
                    TfidfVectorizer(
                        lowercase=True,
                        stop_words="english",
                        ngram_range=(1, 2),
                        min_df=2,
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        solver="liblinear",
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        )
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        report = classification_report(y_test, predictions, output_dict=True, zero_division=0)
        metrics = {
            "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
            "f1_macro": round(float(report["macro avg"]["f1-score"]), 4),
            "precision_macro": round(float(report["macro avg"]["precision"]), 4),
            "recall_macro": round(float(report["macro avg"]["recall"]), 4),
        }
        return model, metrics

    def _save_artifacts(self, df: pd.DataFrame, model: TextClassificationPipeline) -> None:
        csv_path = self.output_dir / CSV_FILENAME
        df.to_csv(csv_path, index=False)

        model_path = self.output_dir / MODEL_FILENAME
        with open(model_path, "wb") as handle:
            pickle.dump(model, handle)

    def _write_metadata(self, df: pd.DataFrame) -> None:
        metadata = {
            "name": "SMS Spam Text Classifier",
            "description": (
                "Binary SMS spam detector trained on the UCI SMS Spam Collection "
                "with a TF-IDF + logistic regression sklearn pipeline."
            ),
            "algorithm": "TF-IDF + LogisticRegression",
            "training_notes": (
                "Dataset source: UCI SMS Spam Collection. "
                "CSV is saved with the text column first because global text "
                "explanation reads the first column as the corpus."
            ),
            "dataset": {
                "name": "SMS Spam Collection",
                "description": (
                    "5,574 English SMS messages labeled as ham or spam from the "
                    "UCI Machine Learning Repository."
                ),
                "n_samples": int(len(df)),
                "feature_specs": [
                    {
                        "name": "text",
                        "dtype": "text",
                        "description": "Raw SMS message text.",
                    }
                ],
                "target_classes": ["ham", "spam"],
                "target_description": "Whether the SMS message is legitimate or spam.",
            },
        }
        metadata_path = self.output_dir / METADATA_FILENAME
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main() -> None:
    trainer = SmsSpamTrainer()
    artifacts = trainer.run()
    print("Saved artifacts:")
    print(f"  Model:    {trainer.output_dir / MODEL_FILENAME}")
    print(f"  CSV:      {trainer.output_dir / CSV_FILENAME}")
    print(f"  Metadata: {trainer.output_dir / METADATA_FILENAME}")
    print("Holdout metrics:")
    for key, value in artifacts.metrics.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
