import pickle

import pytest
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

from src.models.loader import (
    clear_registry,
    get_active,
    get_all,
    load_model,
    register,
    restore_registry,
    save_registry,
)
from src.models import metadata as meta_module
from src.models.metadata import DatasetMetadata, ModelMetadata


@pytest.fixture(autouse=True)
def reset_state():
    """Isolate each test — clear in-memory state before and after."""
    clear_registry()
    meta_module.clear()
    yield
    clear_registry()
    meta_module.clear()


@pytest.fixture
def iris_pkl(tmp_path):
    X, y = load_iris(return_X_y=True)
    clf = DecisionTreeClassifier(max_depth=2).fit(X, y)
    path = tmp_path / "iris.pkl"
    path.write_bytes(pickle.dumps(clf))
    return path


# ---------------------------------------------------------------------------
# load_model
# ---------------------------------------------------------------------------


def test_load_model_returns_correct_type(iris_pkl):
    record = load_model(iris_pkl)
    assert record.model_type == "classifier"
    assert record.framework == "sklearn"
    assert record.n_classes == 3
    assert record.classes == ["0", "1", "2"]


def test_load_model_assigns_unique_id(iris_pkl):
    r1 = load_model(iris_pkl)
    r2 = load_model(iris_pkl)
    assert r1.model_id != r2.model_id


def test_load_model_invalid_pkl_raises(tmp_path):
    bad = tmp_path / "bad.pkl"
    bad.write_bytes(b"not a valid pickle")
    with pytest.raises(Exception):
        load_model(bad)


# ---------------------------------------------------------------------------
# register / get_active / get_all
# ---------------------------------------------------------------------------


def test_register_sets_active(iris_pkl):
    record = load_model(iris_pkl)
    register(record)
    active = get_active()
    assert active is not None
    assert active.model_id == record.model_id


def test_register_multiple_last_becomes_active(iris_pkl):
    r1 = load_model(iris_pkl)
    r2 = load_model(iris_pkl)
    register(r1)
    register(r2)
    assert get_active().model_id == r2.model_id
    assert len(get_all()) == 2


def test_get_active_none_when_empty():
    assert get_active() is None


# ---------------------------------------------------------------------------
# save_registry / restore_registry
# ---------------------------------------------------------------------------


def test_save_and_restore_registry(tmp_path, iris_pkl):
    record = load_model(iris_pkl)
    register(record)
    meta = ModelMetadata(
        name="Test Iris",
        dataset=DatasetMetadata(name="Iris", target_classes=["0", "1", "2"]),
    )
    meta_module.store(record.model_id, meta)

    save_registry(tmp_path)

    # Wipe in-memory state
    clear_registry()
    meta_module.clear()
    assert get_active() is None

    restored_count = restore_registry(tmp_path)
    assert restored_count == 1
    active = get_active()
    assert active is not None
    assert active.model_id == record.model_id
    restored_meta = meta_module.get(active.model_id)
    assert restored_meta is not None
    assert restored_meta.name == "Test Iris"


def test_restore_skips_missing_pkl(tmp_path, iris_pkl):
    record = load_model(iris_pkl)
    register(record)
    save_registry(tmp_path)

    # Delete the .pkl after saving
    record.path.unlink()
    clear_registry()
    meta_module.clear()

    restored_count = restore_registry(tmp_path)
    assert restored_count == 0
    assert get_active() is None


def test_restore_returns_zero_when_no_registry(tmp_path):
    count = restore_registry(tmp_path)
    assert count == 0
