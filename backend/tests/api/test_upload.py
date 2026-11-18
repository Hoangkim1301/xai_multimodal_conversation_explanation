import json
import pickle
from pathlib import Path

import joblib
import pytest
from httpx import ASGITransport, AsyncClient
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from src.api.app import app
from src.models import loader
from src.models import metadata as meta_module

METADATA_JSON = json.dumps(
    {
        "name": "Iris classifier",
        "algorithm": "DecisionTree",
        "dataset": {
            "name": "Iris",
            "feature_specs": [
                {"name": "sepal_length", "dtype": "float"},
                {"name": "sepal_width", "dtype": "float"},
                {"name": "petal_length", "dtype": "float"},
                {"name": "petal_width", "dtype": "float"},
            ],
            "target_classes": ["setosa", "versicolor", "virginica"],
        },
    }
)

MNIST_METADATA_JSON = json.dumps(
    {
        "name": "MNIST TorchScript",
        "algorithm": "MNISTNet",
        "dataset": {
            "name": "MNIST",
            "feature_specs": [],
            "target_classes": [str(i) for i in range(10)],
        },
    }
)

UNSPECIFIED_IMAGE_METADATA_JSON = json.dumps(
    {
        "name": "Generic image model",
        "algorithm": "CNN",
        "dataset": {
            "name": "Custom images",
            "feature_specs": [],
            "target_classes": ["0", "1"],
        },
    }
)

EXPLICIT_IMAGE_METADATA_JSON = json.dumps(
    {
        "name": "Configured image model",
        "algorithm": "CNN",
        "dataset": {
            "name": "Custom images",
            "feature_specs": [],
            "target_classes": ["0", "1"],
        },
        "image_preprocessing": {
            "size": [32, 32],
            "color_mode": "grayscale",
            "resize_mode": "letterbox",
            "pad_value": 0.0,
            "normalize_mean": [0.1307],
            "normalize_std": [0.3081],
        },
    }
)


@pytest.fixture(autouse=True)
def reset_state():
    loader.clear_registry()
    meta_module.clear()
    yield
    loader.clear_registry()
    meta_module.clear()


@pytest.fixture
def iris_pkl_bytes():
    X, y = load_iris(return_X_y=True)
    clf = DecisionTreeClassifier(max_depth=2).fit(X, y)
    return pickle.dumps(clf)


@pytest.fixture
def mnist_pt_bytes():
    path = (
        Path(__file__).resolve().parents[3]
        / "uploads_temp"
        / "picture_model"
        / "mnist_model_scripted.pt"
    )
    return path.read_bytes()


@pytest.fixture
def client():
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


# ---------------------------------------------------------------------------
# POST /upload
# ---------------------------------------------------------------------------


async def test_upload_valid_model(client, iris_pkl_bytes, tmp_path, monkeypatch):
    monkeypatch.setattr("src.config.settings.settings.upload_dir", str(tmp_path))
    response = await client.post(
        "/upload",
        files={"file": ("iris.pkl", iris_pkl_bytes, "application/octet-stream")},
        data={"metadata": METADATA_JSON},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["model_type"] == "classifier"
    assert body["framework"] == "sklearn"
    assert body["n_classes"] == 3
    assert body["feature_names"] == [
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width",
    ]
    assert loader.get_by_id(body["model_id"]).path == (tmp_path / "iris.pkl").resolve()


async def test_invalid_model_replacement_preserves_existing_destination(
    client, iris_pkl_bytes, tmp_path, monkeypatch
):
    monkeypatch.setattr("src.config.settings.settings.upload_dir", str(tmp_path))
    initial = await client.post(
        "/upload",
        files={"file": ("iris.pkl", iris_pkl_bytes, "application/octet-stream")},
        data={"metadata": METADATA_JSON},
    )
    assert initial.status_code == 200
    destination = tmp_path / "iris.pkl"
    original_bytes = destination.read_bytes()

    replacement = await client.post(
        "/upload",
        files={"file": ("iris.pkl", b"not a pickle", "application/octet-stream")},
        data={"metadata": METADATA_JSON},
    )

    assert replacement.status_code == 422
    assert destination.read_bytes() == original_bytes
    assert not list(tmp_path.glob(".upload-*"))


async def test_invalid_image_replacement_preserves_existing_destination(
    client, mnist_pt_bytes, tmp_path, monkeypatch
):
    monkeypatch.setattr("src.config.settings.settings.upload_dir", str(tmp_path))
    destination = tmp_path / "generic-image.pt"
    original_bytes = b"existing destination"
    destination.write_bytes(original_bytes)

    replacement = await client.post(
        "/upload",
        files={"file": ("generic-image.pt", mnist_pt_bytes, "application/octet-stream")},
        data={"metadata": UNSPECIFIED_IMAGE_METADATA_JSON},
    )

    assert replacement.status_code == 422
    assert destination.read_bytes() == original_bytes
    assert not list(tmp_path.glob(".upload-*"))


async def test_upload_persists_metadata_to_registry(client, iris_pkl_bytes, tmp_path, monkeypatch):
    monkeypatch.setattr("src.config.settings.settings.upload_dir", str(tmp_path))
    monkeypatch.setattr(loader, "_DISK_SYNC_ENABLED", True)
    response = await client.post(
        "/upload",
        files={"file": ("iris.pkl", iris_pkl_bytes, "application/octet-stream")},
        data={"metadata": METADATA_JSON},
    )

    assert response.status_code == 200
    model_id = response.json()["model_id"]

    loader.clear_registry()
    meta_module.clear()
    restored = loader.restore_registry(tmp_path)

    assert restored == 1
    restored_meta = meta_module.get(model_id)
    assert restored_meta is not None
    assert restored_meta.name == "Iris classifier"


async def test_upload_joblib_serialized_model(client, tmp_path, monkeypatch):
    monkeypatch.setattr("src.config.settings.settings.upload_dir", str(tmp_path))
    X, y = load_iris(return_X_y=True)
    clf = DecisionTreeClassifier(max_depth=2).fit(X, y)
    joblib_path = tmp_path / "iris_joblib.pkl"
    joblib.dump(clf, joblib_path)

    response = await client.post(
        "/upload",
        files={
            "file": (
                "iris_joblib.pkl",
                joblib_path.read_bytes(),
                "application/octet-stream",
            )
        },
        data={"metadata": METADATA_JSON},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["model_type"] == "classifier"
    assert body["framework"] == "sklearn"
    assert body["n_classes"] == 3


async def test_upload_torchscript_pt_model(client, mnist_pt_bytes, tmp_path, monkeypatch):
    monkeypatch.setattr("src.config.settings.settings.upload_dir", str(tmp_path))
    response = await client.post(
        "/upload",
        files={"file": ("mnist_model_scripted.pt", mnist_pt_bytes, "application/octet-stream")},
        data={"metadata": MNIST_METADATA_JSON},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["model_type"] == "classifier"
    assert body["framework"] == "torch"
    assert body["n_classes"] == 10
    assert body["classes"] == [str(i) for i in range(10)]


async def test_upload_image_model_requires_known_input_contract(
    client, mnist_pt_bytes, tmp_path, monkeypatch
):
    monkeypatch.setattr("src.config.settings.settings.upload_dir", str(tmp_path))
    response = await client.post(
        "/upload",
        files={"file": ("generic-image.pt", mnist_pt_bytes, "application/octet-stream")},
        data={"metadata": UNSPECIFIED_IMAGE_METADATA_JSON},
    )

    assert response.status_code == 422
    detail = response.json()["detail"].lower()
    assert "image preprocessing contract" in detail
    assert "target size" in detail
    assert "normalization metadata" not in detail
    assert "normalization are optional" in detail


async def test_upload_persists_explicit_image_preprocessing_contract(
    client, mnist_pt_bytes, tmp_path, monkeypatch
):
    monkeypatch.setattr("src.config.settings.settings.upload_dir", str(tmp_path))
    monkeypatch.setattr(loader, "_DISK_SYNC_ENABLED", True)
    response = await client.post(
        "/upload",
        files={"file": ("configured-image.pt", mnist_pt_bytes, "application/octet-stream")},
        data={"metadata": EXPLICIT_IMAGE_METADATA_JSON},
    )

    assert response.status_code == 200
    model_id = response.json()["model_id"]
    assert loader.get_by_id(model_id).preprocessing["size"] == [32, 32]

    loader.clear_registry()
    meta_module.clear()
    assert loader.restore_registry(tmp_path) == 1
    restored = loader.get_by_id(model_id)
    assert restored.preprocessing["color_mode"] == "grayscale"
    assert meta_module.get(model_id).image_preprocessing.size == (32, 32)


async def test_upload_wrong_extension(client, tmp_path, monkeypatch):
    monkeypatch.setattr("src.config.settings.settings.upload_dir", str(tmp_path))
    response = await client.post(
        "/upload",
        files={"file": ("model.txt", b"data", "text/plain")},
        data={"metadata": METADATA_JSON},
    )
    assert response.status_code == 422
    detail = response.json()["detail"].lower()
    assert "pkl" in detail and "pt" in detail


async def test_upload_oversized_file(client, iris_pkl_bytes, tmp_path, monkeypatch):
    monkeypatch.setattr("src.config.settings.settings.upload_dir", str(tmp_path))
    monkeypatch.setattr("src.config.settings.settings.max_upload_size_mb", 0)
    response = await client.post(
        "/upload",
        files={"file": ("iris.pkl", iris_pkl_bytes, "application/octet-stream")},
        data={"metadata": METADATA_JSON},
    )
    assert response.status_code == 413
    assert not (tmp_path / "iris.pkl").exists()


async def test_training_data_upload_oversized_file_is_not_persisted(
    client, iris_pkl_bytes, tmp_path, monkeypatch
):
    monkeypatch.setattr("src.config.settings.settings.upload_dir", str(tmp_path))
    model_response = await client.post(
        "/upload",
        files={"file": ("iris.pkl", iris_pkl_bytes, "application/octet-stream")},
        data={"metadata": METADATA_JSON},
    )
    assert model_response.status_code == 200

    monkeypatch.setattr("src.config.settings.settings.max_upload_size_mb", 0)
    response = await client.post(
        "/upload/training-data",
        files={"file": ("training.csv", b"feature,target\n1,yes\n", "text/csv")},
        data={"model_id": model_response.json()["model_id"]},
    )

    assert response.status_code == 413
    assert not list(tmp_path.glob("*_training.csv"))


async def test_training_data_upload_cleans_staging_file_when_promotion_fails(
    client, iris_pkl_bytes, tmp_path, monkeypatch
):
    monkeypatch.setattr("src.config.settings.settings.upload_dir", str(tmp_path))
    model_response = await client.post(
        "/upload",
        files={"file": ("iris.pkl", iris_pkl_bytes, "application/octet-stream")},
        data={"metadata": METADATA_JSON},
    )
    assert model_response.status_code == 200
    model_id = model_response.json()["model_id"]
    destination = tmp_path / f"{model_id}_training.csv"
    destination.write_bytes(b"existing destination")

    original_replace = Path.replace

    def fail_training_promotion(path, target):
        if path.name.startswith(".training-"):
            raise OSError("training promotion failed")
        return original_replace(path, target)

    monkeypatch.setattr(Path, "replace", fail_training_promotion)
    with pytest.raises(OSError, match="training promotion failed"):
        await client.post(
            "/upload/training-data",
            files={"file": ("training.csv", b"feature,target\n1,yes\n", "text/csv")},
            data={"model_id": model_id},
        )

    assert destination.read_bytes() == b"existing destination"
    assert not list(tmp_path.glob(".training-*"))


async def test_training_data_upload_succeeds_in_limit(
    client, iris_pkl_bytes, tmp_path, monkeypatch
):
    monkeypatch.setattr("src.config.settings.settings.upload_dir", str(tmp_path))
    model_response = await client.post(
        "/upload",
        files={"file": ("iris.pkl", iris_pkl_bytes, "application/octet-stream")},
        data={"metadata": METADATA_JSON},
    )
    assert model_response.status_code == 200
    model_id = model_response.json()["model_id"]

    response = await client.post(
        "/upload/training-data",
        files={"file": ("training.csv", b"feature,target\n1,yes\n", "text/csv")},
        data={"model_id": model_id},
    )

    assert response.status_code == 200
    assert (tmp_path / f"{model_id}_training.csv").read_text() == "feature,target\n1,yes\n"
    assert not list(tmp_path.glob(".training-*"))


async def test_upload_invalid_metadata(client, iris_pkl_bytes, tmp_path, monkeypatch):
    monkeypatch.setattr("src.config.settings.settings.upload_dir", str(tmp_path))
    response = await client.post(
        "/upload",
        files={"file": ("iris.pkl", iris_pkl_bytes, "application/octet-stream")},
        data={"metadata": "not-valid-json"},
    )
    assert response.status_code == 422


async def test_upload_invalid_pkl(client, tmp_path, monkeypatch):
    monkeypatch.setattr("src.config.settings.settings.upload_dir", str(tmp_path))
    response = await client.post(
        "/upload",
        files={"file": ("broken.pkl", b"garbage bytes", "application/octet-stream")},
        data={"metadata": METADATA_JSON},
    )
    assert response.status_code == 422
    assert "load" in response.json()["detail"].lower()


@pytest.mark.parametrize(
    ("card", "status"),
    [
        (b"---\nlanguage: [en]\n---\n# Iris\nTrained on flowers.", 200),
        (b"---\nlanguage: [\n---\n# Iris", 422),
        (b"\xff", 422),
        (b"x" * (1024 * 1024 + 1), 422),
    ],
)
async def test_model_card_upload(card, status, client, iris_pkl_bytes, tmp_path, monkeypatch):
    monkeypatch.setattr("src.config.settings.settings.upload_dir", str(tmp_path))
    monkeypatch.setattr(loader, "_DISK_SYNC_ENABLED", True)
    response = await client.post(
        "/upload",
        files={"file": ("iris.pkl", iris_pkl_bytes), "model_card": ("README.md", card)},
        data={"metadata": METADATA_JSON},
    )
    assert response.status_code == status
    if status == 200:
        model_id = response.json()["model_id"]
        loader.clear_registry()
        meta_module.clear()
        loader.restore_registry(tmp_path)
        assert meta_module.get(model_id).model_card == card.decode()
        download = await client.get(f"/models/{model_id}/card")
        assert download.status_code == 200
        assert download.text == card.decode()
    else:
        assert not (tmp_path / "iris.pkl").exists()
