"""Train the three text classifiers used by the evaluation text suite.

Run from the repository root:

    .venv/Scripts/python.exe text_models/train_text_models.py

Each model is a plain sklearn Pipeline (vectorizer + classifier) that exposes
predict_proba, so the loader detects it as a text model. The .pkl files are written next to
their training CSV and are git-ignored; the CSV is the file to upload as training data.
"""

import pickle
from pathlib import Path

import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).parent

MODELS = {
    "movie_review_tfidf_logreg_model": (
        ROOT / "Movie review" / "movie_review_training_data.csv",
        lambda: Pipeline(
            [
                ("tfidf", TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=3)),
                ("clf", LogisticRegression(max_iter=1000)),
            ]
        ),
    ),
    "ag_news_tfidf_svm_model": (
        ROOT / "AG news" / "ag_news_training_data.csv",
        lambda: Pipeline(
            [
                ("tfidf", TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=3)),
                ("clf", CalibratedClassifierCV(LinearSVC(), cv=3)),
            ]
        ),
    ),
    "sms_spam_count_naive_bayes_model": (
        ROOT / "SPAM" / "sms_spam_training_data.csv",
        lambda: Pipeline(
            [
                ("count", CountVectorizer(lowercase=True)),
                ("clf", MultinomialNB()),
            ]
        ),
    ),
}


def main() -> None:
    for name, (csv_path, build) in MODELS.items():
        df = pd.read_csv(csv_path).dropna(subset=["text", "label"])
        x_train, x_test, y_train, y_test = train_test_split(
            df["text"], df["label"], test_size=0.2, random_state=0, stratify=df["label"]
        )
        model = build().fit(x_train, y_train)
        held_out = accuracy_score(y_test, model.predict(x_test))
        model = build().fit(df["text"], df["label"])
        out = csv_path.parent / f"{name}.pkl"
        out.write_bytes(pickle.dumps(model))
        print(f"{name}: rows={len(df)} classes={list(model.classes_)} held_out_acc={held_out:.3f}")


if __name__ == "__main__":
    main()
