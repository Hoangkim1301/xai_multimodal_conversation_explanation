"""Train the three text benchmark models and write their artifacts.

Run from the repository root:

    .venv/Scripts/python.exe benchmark_models/text/train_text.py

Each model is a plain sklearn Pipeline (vectorizer + classifier with predict_proba) pickled to
model.pkl, next to training.csv (columns text,label with string labels, at most 5000 stratified
rows) and card.json. The datasets are downloaded straight from the Hugging Face hub with the
standard library, so the `datasets` package is not required. Raw downloads are kept in memory.
"""

import io
import json
import pickle
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).parent
HF_DATASETS = "https://huggingface.co/datasets"
MAX_ROWS = 5000
EMOTION_NAMES = {0: "sadness", 1: "joy", 2: "love", 3: "anger", 4: "fear", 5: "surprise"}


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=300) as response:
        return response.read()


def load_financial_phrasebank() -> pd.DataFrame:
    url = f"{HF_DATASETS}/takala/financial_phrasebank/resolve/main/data/FinancialPhraseBank-v1.0.zip"
    archive = zipfile.ZipFile(io.BytesIO(fetch(url)))
    raw = archive.read("FinancialPhraseBank-v1.0/Sentences_AllAgree.txt").decode("cp1252")
    rows = []
    for line in raw.split("\n"):  # not splitlines(): it breaks on characters inside sentences
        if line.strip():
            text, label = line.rsplit("@", 1)
            rows.append((text.strip(), label.strip()))
    return pd.DataFrame(rows, columns=["text", "label"])


def load_emotion() -> pd.DataFrame:
    url = f"{HF_DATASETS}/dair-ai/emotion/resolve/main/split/train-00000-of-00001.parquet"
    df = pd.read_parquet(io.BytesIO(fetch(url)))
    df["label"] = df["label"].map(EMOTION_NAMES)
    return df[["text", "label"]]


def load_banking77() -> pd.DataFrame:
    url = f"{HF_DATASETS}/PolyAI/banking77/resolve/main/data/train-00000-of-00001.parquet"
    data = fetch(url)
    # The label names are stored in the parquet schema metadata (same list as the dataset card).
    schema = pq.read_schema(io.BytesIO(data))
    names = json.loads(schema.metadata[b"huggingface"])["info"]["features"]["label"]["names"]
    df = pd.read_parquet(io.BytesIO(data))
    df["label"] = df["label"].map(lambda idx: names[idx])
    return df[["text", "label"]]


def sample_stratified(df: pd.DataFrame, max_rows: int) -> pd.DataFrame:
    if len(df) <= max_rows:
        return df.reset_index(drop=True)
    sampled, _ = train_test_split(
        df, train_size=max_rows, stratify=df["label"], random_state=0
    )
    return sampled.reset_index(drop=True)


MODELS = {
    "financial-phrasebank": {
        "load": load_financial_phrasebank,
        "build": lambda: Pipeline(
            [
                ("count", CountVectorizer(ngram_range=(1, 2), min_df=2)),
                ("clf", MultinomialNB()),
            ]
        ),
        "algorithm": "CountVectorizer (word 1-2 grams) + MultinomialNB",
        "description": (
            "A multinomial Naive Bayes model over word unigram and bigram counts that labels "
            "English financial news sentences as positive, negative or neutral. Training uses "
            "the sentences_allagree subset of Financial PhraseBank, where all annotators agreed."
        ),
        "dataset_name": "Financial PhraseBank (config sentences_allagree)",
        "dataset_url": "https://huggingface.co/datasets/takala/financial_phrasebank",
        "license": "cc-by-nc-sa-3.0",
        "example_texts": [
            "Last year 's net sales rose to EUR 68.3 million from EUR 62.2 million .",
            "Operating loss totalled EUR 0.9 mn , down from a profit of EUR 2.7 mn .",
            "The issuer is solely responsible for the content of this announcement .",
            "Cargo traffic fell 1 % year-on-year to 8,561 tonnes in September 2009 .",
        ],
    },
    "emotion": {
        "load": load_emotion,
        "build": lambda: Pipeline(
            [
                ("tfidf", TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=3)),
                ("clf", LogisticRegression(max_iter=1000)),
            ]
        ),
        "algorithm": "TfidfVectorizer (word 1-2 grams) + LogisticRegression",
        "description": (
            "A TF-IDF logistic regression that assigns one of six emotions (sadness, joy, love, "
            "anger, fear, surprise) to short English Twitter messages. Labels are mapped from the "
            "dataset's integer ids using the id order on the dataset card."
        ),
        "dataset_name": "Emotion (dair-ai/emotion, train split)",
        "dataset_url": "https://huggingface.co/datasets/dair-ai/emotion",
        "license": "other (as stated on the dataset card)",
        "example_texts": [
            "im feeling quite sad and sorry for myself but ill snap out of it soon",
            "i start to feel more appreciative of what god has done for me",
            "i am just feeling cranky and blue",
            "i feel like a faithful servant",
        ],
    },
    "banking77": {
        "load": load_banking77,
        "build": lambda: Pipeline(
            [
                ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2)),
                ("clf", CalibratedClassifierCV(LinearSVC(), cv=3)),
            ]
        ),
        "algorithm": "TfidfVectorizer (word 1-2 grams) + CalibratedClassifierCV(LinearSVC, cv=3)",
        "description": (
            "A TF-IDF linear SVM with sigmoid probability calibration (3-fold) that assigns one of "
            "77 banking intents to English online-banking customer queries. The calibration step "
            "provides predict_proba for the SVM scores."
        ),
        "dataset_name": "BANKING77 (PolyAI/banking77, train split)",
        "dataset_url": "https://huggingface.co/datasets/PolyAI/banking77",
        "license": "cc-by-4.0",
        "example_texts": [
            "How do I locate my card?",
            "I need to know your exchange rates.",
            "The app denied my topped up.",
            "I've tried numerous times to submit a transfer of funds. Why isn't it going through?",
        ],
    },
}


def main() -> None:
    for name, spec in MODELS.items():
        out_dir = ROOT / name
        out_dir.mkdir(exist_ok=True)

        df = spec["load"]().dropna(subset=["text", "label"])
        df = sample_stratified(df, MAX_ROWS)
        df[["text", "label"]].to_csv(out_dir / "training.csv", index=False)

        x_train, x_test, y_train, y_test = train_test_split(
            df["text"], df["label"], test_size=0.2, random_state=0, stratify=df["label"]
        )
        held_out = accuracy_score(y_test, spec["build"]().fit(x_train, y_train).predict(x_test))

        model = spec["build"]().fit(df["text"], df["label"])
        (out_dir / "model.pkl").write_bytes(pickle.dumps(model))

        card = {
            "name": name,
            "algorithm": spec["algorithm"],
            "description": spec["description"],
            "training_notes": (
                f"Held-out accuracy {held_out:.3f} on a stratified 80/20 split of training.csv "
                f"(random_state=0, {len(y_test)} test rows). The saved model is refit on all "
                f"{len(df)} training rows."
            ),
            "dataset_name": spec["dataset_name"],
            "dataset_url": spec["dataset_url"],
            "license": spec["license"],
            "class_labels": [str(label) for label in model.classes_],
            "example_texts": spec["example_texts"],
        }
        (out_dir / "card.json").write_text(
            json.dumps(card, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(
            f"{name}: rows={len(df)} classes={len(model.classes_)} "
            f"held_out_acc={held_out:.3f} model_bytes={(out_dir / 'model.pkl').stat().st_size}"
        )


if __name__ == "__main__":
    main()
