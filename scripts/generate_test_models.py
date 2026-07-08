"""Generate test .pkl models for Image and Text modalities for M3 testing.

Usage:
    python scripts/generate_test_models.py

Output:
    uploads/image_model.pkl   — PyTorch TinyCNN (3-class image classifier)
    uploads/text_model.pkl    — sklearn text pipeline (sentiment classifier)
"""

import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Import TinyCNN from the backend so pickle serialisation works across contexts
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
from src.models.text import TextClassificationPipeline
from src.xai.test_models import TinyCNN

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "uploads"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def train_image_model() -> nn.Module:
    print("Training TinyCNN image model ...")
    model = TinyCNN(n_classes=3)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    X = torch.randn(50, 3, 32, 32)
    y = torch.randint(0, 3, (50,))
    for epoch in range(40):
        optimizer.zero_grad()
        loss = F.cross_entropy(model(X), y)
        loss.backward()
        optimizer.step()
    model.eval()
    model.classes_ = ["cat", "dog", "bird"]
    return model


# ──────────────────────────────────────────────
# 2. Text Model: sklearn Pipeline
# ──────────────────────────────────────────────

def train_text_model() -> Pipeline:
    print("Training sklearn text pipeline on synthetic data ...")
    texts = [
        "this movie was great wonderful excellent amazing fantastic",
        "amazing film loved it very much brilliant acting",
        "fantastic acting brilliant performance loved every minute",
        "terrible movie awful boring waste of time horrible",
        "horrible film worst ever seen disappointing",
        "disappointing boring and dull terrible acting",
        "good movie but not great average at best",
        "bad acting ruined the film was terrible",
        "decent film could be better not impressed",
        "average movie nothing special mediocre",
    ]
    labels = [1, 1, 1, 0, 0, 0, 0, 0, 0, 0]

    pipeline = TextClassificationPipeline([
        ("vec", TfidfVectorizer(stop_words="english")),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    pipeline.fit(texts, labels)
    return pipeline


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def main():
    # -- Image model --
    image_model = train_image_model()
    img_path = OUTPUT_DIR / "image_model.pkl"
    with open(img_path, "wb") as f:
        pickle.dump(image_model, f)
    print(f"  -> Saved {img_path}  ({img_path.stat().st_size / 1024:.1f} KB)")

    # -- Text model --
    text_model = train_text_model()
    txt_path = OUTPUT_DIR / "text_model.pkl"
    with open(txt_path, "wb") as f:
        pickle.dump(text_model, f)
    print(f"  -> Saved {txt_path}  ({txt_path.stat().st_size / 1024:.1f} KB)")

    print("\nDone. You can now upload through the UI or test via API.")
    print("  Image: uploads/image_model.pkl  (modality=image)")
    print("  Text:  uploads/text_model.pkl   (modality=text)")


if __name__ == "__main__":
    main()
