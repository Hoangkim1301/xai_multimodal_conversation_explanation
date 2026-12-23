import json
import pickle

import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.config.settings import settings
from src.models import loader, samples
from src.models import metadata as meta_module


@pytest.fixture
def shipped(tmp_path, monkeypatch):
    sample = tmp_path / "samples" / "tiny"
    sample.mkdir(parents=True)
    training = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "target": ["a", "a", "b", "b"]})
    training.to_csv(sample / "training.csv", index=False)
    model = LogisticRegression().fit(training[["x"]], training["target"])
    (sample / "model.pkl").write_bytes(pickle.dumps(model))
    card = {
        "name": "Tiny model",
        "algorithm": "LogisticRegression",
        "description": "A tiny model.",
        "training_notes": "Four rows.",
        "dataset_name": "Tiny",
        "dataset_url": "https://example.org/tiny",
        "license": "CC0 1.0",
        "feature_types": {"x": "numeric"},
        "class_labels": ["a", "b"],
    }
    (sample / "card.json").write_text(json.dumps(card), encoding="utf-8")

    monkeypatch.setattr(settings, "simxai_samples_dir", str(tmp_path / "samples"))
    monkeypatch.setattr(settings, "upload_dir", str(tmp_path / "uploads"))
    loader.clear_registry()
    meta_module.clear()
    yield sample
    loader.clear_registry()
    meta_module.clear()


def test_loading_registers_each_sample_once(shipped):
    assert samples.list_samples() == [{"id": "tiny", "loaded": False}]

    (model_id,) = samples.load_samples()

    assert samples.load_samples() == []
    assert samples.list_samples() == [{"id": "tiny", "loaded": True}]
    record = loader.get_by_id(model_id)
    assert meta_module.get(model_id).name == "tiny"  # the folder name, as the prompts use it
    assert record.classes == ["a", "b"]
    assert record.training_data_path.is_file()
    (feature,) = meta_module.get(model_id).dataset.feature_specs
    assert (feature.min_value, feature.max_value, feature.feature_mean) == (0.0, 3.0, 1.5)


def test_deleting_a_loaded_sample_keeps_the_shipped_files(shipped):
    (model_id,) = samples.load_samples()

    loader.delete_model(model_id)

    assert (shipped / "model.pkl").is_file()
    assert samples.list_samples() == [{"id": "tiny", "loaded": False}]


def test_no_samples_without_a_samples_directory(monkeypatch):
    monkeypatch.setattr(settings, "simxai_samples_dir", "")

    assert samples.list_samples() == []
