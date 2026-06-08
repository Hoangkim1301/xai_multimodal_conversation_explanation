"""Unit tests for training_data_path persistence in loader."""

import pickle
from pathlib import Path

import pytest
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

from src.models import loader


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def reset_state():
    loader.clear_registry()
    yield
    loader.clear_registry()


@pytest.fixture
def iris_record(tmp_path):
    X, y = load_iris(return_X_y=True)
    clf = DecisionTreeClassifier(max_depth=2).fit(X, y)
    path = tmp_path / "iris.pkl"
    path.write_bytes(pickle.dumps(clf))
    record = loader.load_model(path)
    loader.register(record)
    return record


# ---------------------------------------------------------------------------
# set_training_data
# ---------------------------------------------------------------------------

class TestSetTrainingData:

    def test_set_training_data_persists(self, iris_record, tmp_path):
        tdp = tmp_path / "iris_training.csv"
        tdp.write_text("a,b\n1,2\n")
        result = loader.set_training_data(iris_record.model_id, tdp)
        assert result is True
        assert loader.get_by_id(iris_record.model_id).training_data_path == tdp

    def test_set_training_data_unknown_model(self, tmp_path):
        result = loader.set_training_data("nonexistent-id", tmp_path / "x.csv")
        assert result is False

    def test_training_data_path_survives_save_restore(self, iris_record, tmp_path):
        tdp = tmp_path / "iris_training.csv"
        tdp.write_text("a,b\n1,2\n")
        loader.set_training_data(iris_record.model_id, tdp)

        # Save and wipe in-memory
        loader.save_registry(tmp_path)
        loader._REGISTRY.clear()
        loader._ACTIVE_MODEL_ID = None

        # Restore
        loader.restore_registry(tmp_path)
        record = loader.get_by_id(iris_record.model_id)
        assert record is not None
        assert record.training_data_path == tdp


# ---------------------------------------------------------------------------
# get_by_id
# ---------------------------------------------------------------------------

class TestGetById:

    def test_get_by_id_returns_record(self, iris_record):
        found = loader.get_by_id(iris_record.model_id)
        assert found is not None
        assert found.model_id == iris_record.model_id

    def test_get_by_id_returns_none_for_unknown(self):
        assert loader.get_by_id("no-such-id") is None
