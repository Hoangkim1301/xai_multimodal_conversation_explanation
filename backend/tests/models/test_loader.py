import json
import pickle
from types import SimpleNamespace

import joblib
import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from src.models import metadata as meta_module
from src.models.loader import (
    ModelRecord,
    _detect_framework,
    _detect_modality,
    clear_registry,
    get_active,
    get_all,
    get_by_id,
    load_model,
    register,
    restore_registry,
    save_registry,
)
from src.models.metadata import DatasetMetadata, ImagePreprocessingMetadata, ModelMetadata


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
    with pytest.raises(pickle.UnpicklingError):
        load_model(bad)


def test_load_model_joblib_serialized_pkl(tmp_path):
    X, y = load_iris(return_X_y=True)
    clf = DecisionTreeClassifier(max_depth=2).fit(X, y)
    path = tmp_path / "iris_joblib.pkl"
    joblib.dump(clf, path)

    record = load_model(path)

    assert record.model_type == "classifier"
    assert record.framework == "sklearn"
    assert record.n_classes == 3


def test_load_and_restore_joblib_pipeline_with_nested_object_array(tmp_path, monkeypatch):
    model = Pipeline([])
    model.labels = np.array(["student"], dtype=object)
    model.steps = [("estimator", DecisionTreeRegressor())]
    model.fit([[0], [1]], [2, 5])
    path = tmp_path / "student.pkl"
    joblib.dump(model, path)

    def load_nested_array(file):
        # Plain pickle can report success while returning only a nested array.
        return model.labels

    monkeypatch.setattr("src.models.loader.pickle", SimpleNamespace(load=load_nested_array))
    record = load_model(path)
    assert isinstance(record.model, Pipeline)
    assert record.model.predict([[1]]).tolist() == [5]

    # Simulate a registry entry written by the old pickle-first loader.
    record.modality = record.model_type = record.framework = "unknown"
    register(record)
    save_registry(tmp_path)
    clear_registry()

    assert restore_registry(tmp_path) == 1
    restored = get_by_id(record.model_id)
    assert (restored.modality, restored.model_type, restored.framework) == (
        "tabular",
        "regressor",
        "sklearn",
    )
    persisted = json.loads((tmp_path / "registry.json").read_text())
    assert persisted["models"][record.model_id]["modality"] == "tabular"


def test_load_model_explains_missing_torchscript_data(tmp_path):
    import torch

    path = tmp_path / "weights.pt"
    torch.save(torch.nn.Linear(2, 1).state_dict(), path)

    with pytest.raises(ValueError, match="requires a TorchScript") as error:
        load_model(path)
    assert "torch.jit.script" in str(error.value)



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


# ---------------------------------------------------------------------------
# Modality detection
# ---------------------------------------------------------------------------


def test_modality_sklearn_classifier_is_tabular(iris_pkl):
    record = load_model(iris_pkl)
    assert record.modality == "tabular"


def test_modality_sklearn_pipeline_is_tabular():
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", DecisionTreeClassifier(max_depth=2))])
    # sklearn's Pipeline is recognizable by is_classifier/is_regressor regardless of fit state
    assert _detect_modality(pipe) == "tabular"


def test_modality_sklearn_text_pipeline_is_text():
    pipe = Pipeline(
        [
            ("vectorizer", TfidfVectorizer()),
            ("classifier", LogisticRegression()),
        ]
    )

    assert _detect_modality(pipe) == "text"


def test_modality_unknown_for_random_object():
    class RandomModel:
        pass

    assert _detect_modality(RandomModel()) == "unknown"


# ---------------------------------------------------------------------------
# Framework detection
# ---------------------------------------------------------------------------


def test_framework_sklearn_returns_sklearn(iris_pkl):
    record = load_model(iris_pkl)
    assert record.framework == "sklearn"


def test_framework_unknown_for_random_object():
    class RandomModel:
        pass

    assert _detect_framework(RandomModel()) == "unknown"


# ---------------------------------------------------------------------------
# Preprocessing roundtrip
# ---------------------------------------------------------------------------


def test_preprocessing_survives_save_restore(tmp_path, iris_pkl):
    record = load_model(iris_pkl)
    record.preprocessing = {"scaler": "StandardScaler", "normalizer": "minmax"}
    register(record)
    save_registry(tmp_path)

    clear_registry()
    meta_module.clear()
    restore_registry(tmp_path)

    restored = get_active()
    assert restored is not None
    assert restored.preprocessing == {"scaler": "StandardScaler", "normalizer": "minmax"}


def test_apply_metadata_hints_prefers_explicit_image_contract(iris_pkl):
    record = load_model(iris_pkl)
    metadata = ModelMetadata(
        name="Image classifier",
        dataset=DatasetMetadata(name="Images"),
        image_preprocessing=ImagePreprocessingMetadata(
            size=(224, 224),
            color_mode="rgb",
            resize_mode="letterbox",
        ),
    )

    from src.models.loader import apply_metadata_hints

    apply_metadata_hints(record, metadata, source_name="generic-image.pkl")

    assert record.modality == "image"
    assert record.preprocessing["size"] == [224, 224]
    assert record.preprocessing["resize_mode"] == "letterbox"


def test_get_by_id_repairs_known_cifar_image_contract(tmp_path):
    record = ModelRecord(
        model_id="cifar-model",
        path=tmp_path / "cifar10_eager_cnn.pkl",
        model=object(),
        model_type="classifier",
        framework="torch",
        modality="image",
        n_classes=10,
        classes=[str(i) for i in range(10)],
        preprocessing={"color_mode": "rgb"},
    )
    register(record)
    meta_module.store(
        record.model_id,
        ModelMetadata(
            name="cifar10_eager_cnn",
            algorithm="PyTorch Convolutional Neural Network",
            dataset=DatasetMetadata(name="CIFAR-10"),
        ),
    )

    repaired = get_by_id(record.model_id)

    assert repaired.preprocessing["size"] == [32, 32]
    assert repaired.preprocessing["resize_mode"] == "letterbox"


# ---------------------------------------------------------------------------
# Backward compatibility
# ---------------------------------------------------------------------------


def test_backward_compat_registry_without_modality(tmp_path, iris_pkl):
    record = load_model(iris_pkl)
    register(record)
    save_registry(tmp_path)

    # Manually remove modality and preprocessing from registry.json to simulate old format
    registry_path = tmp_path / "registry.json"
    data = json.loads(registry_path.read_text(encoding="utf-8"))
    for model_id in data["models"]:
        data["models"][model_id].pop("modality", None)
        data["models"][model_id].pop("preprocessing", None)
    registry_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    clear_registry()
    meta_module.clear()
    restored_count = restore_registry(tmp_path)

    assert restored_count == 1
    restored = get_active()
    assert restored is not None
    assert restored.modality == "unknown"
    assert restored.preprocessing is None


# ---------------------------------------------------------------------------
# Modality persistence
# ---------------------------------------------------------------------------


def test_modality_persists_through_save_restore(tmp_path, iris_pkl):
    record = load_model(iris_pkl)
    assert record.modality == "tabular"
    register(record)
    save_registry(tmp_path)

    clear_registry()
    meta_module.clear()
    restore_registry(tmp_path)

    restored = get_active()
    assert restored is not None
    assert restored.modality == "tabular"


def test_apply_metadata_hints_drops_target_values_for_regressors(tmp_path):
    from sklearn.tree import DecisionTreeRegressor
    from src.models.loader import apply_metadata_hints

    path = tmp_path / "reg.pkl"
    path.write_bytes(pickle.dumps(DecisionTreeRegressor().fit([[0.0], [1.0], [2.0]], [10, 20, 30])))
    record = load_model(path)
    meta = ModelMetadata(
        name="reg", dataset=DatasetMetadata(name="d", target_classes=["10", "20", "30"])
    )

    apply_metadata_hints(record, meta)

    assert record.model_type == "regressor"
    assert record.classes is None
    assert meta.dataset.target_classes == []
