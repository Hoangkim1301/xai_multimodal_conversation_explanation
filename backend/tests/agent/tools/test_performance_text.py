import pickle

import pandas as pd
import pytest
from src.agent.tools.performance.tool import get_model_performance
from src.models import loader
from src.models import metadata as meta_module
from src.models.metadata import DatasetMetadata, FeatureSpec, ModelMetadata
from src.models.text import TextClassificationPipeline


@pytest.fixture(autouse=True)
def isolate_text_model_registry(monkeypatch, tmp_path):
    from src.config.settings import settings

    monkeypatch.setattr(settings, "upload_dir", str(tmp_path / "uploads"))
    monkeypatch.setattr(loader, "_REGISTRY", {})
    monkeypatch.setattr(loader, "_ACTIVE_MODEL_ID", None)
    monkeypatch.setattr(loader, "_DISK_SYNC_ENABLED", True)
    monkeypatch.setattr(meta_module, "_METADATA_STORE", {})


def test_get_model_performance_text_uses_text_column(tmp_path):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    model = TextClassificationPipeline(
        [
            ("vec", TfidfVectorizer()),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )
    texts = [
        "hello friend how are you",
        "claim your free prize now",
        "see you at lunch tomorrow",
        "win cash call now",
    ]
    labels = ["ham", "spam", "ham", "spam"]
    model.fit(texts, labels)

    model_path = tmp_path / "sms_text.pkl"
    with open(model_path, "wb") as handle:
        pickle.dump(model, handle)

    record = loader.load_model(model_path)
    meta = ModelMetadata(
        name="SMS Text",
        algorithm="TF-IDF + LogisticRegression",
        dataset=DatasetMetadata(
            name="SMS",
            n_samples=len(texts),
            feature_specs=[FeatureSpec(name="text", dtype="text")],
            target_classes=["ham", "spam"],
            target_description="Ham or spam",
        ),
    )
    meta_module.store(record.model_id, meta)
    loader.register(record)

    training_path = tmp_path / "training.csv"
    pd.DataFrame({"text": texts, "label": labels}).to_csv(training_path, index=False)
    loader.set_training_data(record.model_id, training_path)

    result = get_model_performance.invoke({"metric": "all"})

    assert "error" not in result
    assert result["accuracy"] >= 0.0
    assert result["n_samples"] == len(texts)


def test_get_model_performance_text_reports_missing_text_column(tmp_path):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    model = TextClassificationPipeline(
        [("vec", TfidfVectorizer()), ("clf", LogisticRegression(max_iter=1000))]
    )
    texts = ["hello friend", "claim your prize", "see you soon", "win cash now"]
    labels = ["ham", "spam", "ham", "spam"]
    model.fit(texts, labels)
    model_path = tmp_path / "sms_text.pkl"
    with open(model_path, "wb") as handle:
        pickle.dump(model, handle)
    record = loader.load_model(model_path)
    meta_module.store(
        record.model_id,
        ModelMetadata(
            name="SMS Text",
            dataset=DatasetMetadata(
                name="SMS",
                feature_specs=[FeatureSpec(name="text", dtype="text")],
                target_classes=["ham", "spam"],
            ),
        ),
    )
    loader.register(record)
    training_path = tmp_path / "training.csv"
    pd.DataFrame({"message": texts, "label": labels}).to_csv(training_path, index=False)
    loader.set_training_data(record.model_id, training_path)

    result = get_model_performance.invoke({"metric": "all"})

    assert "error" in result
    assert "text" in result["error"]
