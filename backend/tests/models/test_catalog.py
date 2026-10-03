import pickle

import pytest
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from src.models import loader
from src.models import metadata as meta_module
from src.models.catalog import build_model_catalog
from src.models.loader import ModelRecord
from src.models.metadata import DatasetMetadata, FeatureSpec, ModelMetadata


@pytest.fixture(autouse=True)
def reset_state():
    loader.clear_registry()
    meta_module.clear()
    yield
    loader.clear_registry()
    meta_module.clear()


def test_build_model_catalog_refreshes_registry_before_reading(tmp_path, monkeypatch):
    refreshed = False

    def refresh_registry():
        nonlocal refreshed
        refreshed = True
        return None

    monkeypatch.setattr(loader, "get_active", refresh_registry)
    assert build_model_catalog() == []
    assert refreshed


def test_build_model_catalog_contains_compact_routing_fields(tmp_path):
    X, y = load_iris(return_X_y=True)
    clf = DecisionTreeClassifier(max_depth=2).fit(X, y)
    path = tmp_path / "iris.pkl"
    path.write_bytes(pickle.dumps(clf))

    record = loader.load_model(path)
    loader.register(record)
    meta_module.store(
        record.model_id,
        ModelMetadata(
            name="Iris classifier",
            algorithm="DecisionTree",
            description="Flower species classifier.",
            training_notes="Trained on the classic Iris dataset.",
            dataset=DatasetMetadata(
                name="Iris",
                description="Measurements of iris flowers.",
                feature_specs=[
                    FeatureSpec(name="sepal_length", dtype="float"),
                    FeatureSpec(name="sepal_width", dtype="float"),
                    FeatureSpec(name="petal_length", dtype="float"),
                    FeatureSpec(name="petal_width", dtype="float"),
                ],
                target_classes=["setosa", "versicolor", "virginica"],
            ),
        ),
    )

    catalog = build_model_catalog()

    assert len(catalog) == 1
    entry = catalog[0]
    assert entry["name"] == "Iris classifier"
    assert entry["modality"] == "tabular"
    assert entry["dataset_name"] == "Iris"
    assert "Preview:" in entry["feature_summary"]
    assert entry["routing_hints"]


def test_build_model_catalog_exposes_image_preprocessing_contract(tmp_path):
    path = tmp_path / "image.pkl"
    path.write_bytes(pickle.dumps(object()))
    record = ModelRecord(
        model_id="image-model",
        path=path,
        model=object(),
        model_type="classifier",
        framework="torch",
        modality="image",
        n_classes=2,
        classes=["cat", "dog"],
        preprocessing={
            "size": [32, 32],
            "color_mode": "rgb",
            "resize_mode": "letterbox",
            "pad_value": 0.0,
            "normalize_mean": [0.5, 0.5, 0.5],
            "normalize_std": [0.5, 0.5, 0.5],
        },
    )
    loader.register(record)
    meta_module.store(
        record.model_id,
        ModelMetadata(
            name="Image classifier",
            dataset=DatasetMetadata(name="Images", target_classes=["cat", "dog"]),
            image_preprocessing=record.preprocessing,
        ),
    )

    entry = build_model_catalog()[0]

    assert entry["image_preprocessing"]["size"] == [32, 32]
    assert entry["image_preprocessing"]["resize_mode"] == "letterbox"
