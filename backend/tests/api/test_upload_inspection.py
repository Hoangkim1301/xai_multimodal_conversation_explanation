import pickle
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

from src.api.app import app
from src.models import loader, metadata as meta_module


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
    return pickle.dumps(DecisionTreeClassifier(max_depth=2).fit(X, y))


@pytest.fixture
def client():
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


async def test_inspect_model_returns_suggestions_without_registering(
    client, iris_pkl_bytes, tmp_path, monkeypatch
):
    monkeypatch.setattr("src.config.settings.settings.upload_dir", str(tmp_path))

    response = await client.post(
        "/upload/inspect",
        files={"file": ("iris.pkl", iris_pkl_bytes, "application/octet-stream")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["model_type"] == "classifier"
    assert body["framework"] == "sklearn"
    assert body["fields"]["algorithm"]["value"] == "DecisionTreeClassifier"
    assert body["fields"]["target_classes"]["value"] == ["0", "1", "2"]
    assert loader.get_all() == []
    assert not (tmp_path / "registry.json").exists()
    inspection_files = list(tmp_path.glob(".inspection-*"))
    assert inspection_files == []


async def test_inspect_model_rejects_wrong_extension(client, tmp_path, monkeypatch):
    monkeypatch.setattr("src.config.settings.settings.upload_dir", str(tmp_path))

    response = await client.post(
        "/upload/inspect",
        files={"file": ("model.txt", b"data", "text/plain")},
    )

    assert response.status_code == 422
    assert "pkl" in response.json()["detail"]
    assert list(tmp_path.iterdir()) == []


async def test_inspect_model_rejects_oversized_file(
    client, iris_pkl_bytes, tmp_path, monkeypatch
):
    monkeypatch.setattr("src.config.settings.settings.upload_dir", str(tmp_path))
    monkeypatch.setattr("src.config.settings.settings.max_upload_size_mb", 0)

    response = await client.post(
        "/upload/inspect",
        files={"file": ("iris.pkl", iris_pkl_bytes, "application/octet-stream")},
    )

    assert response.status_code == 413
    assert list(tmp_path.iterdir()) == []


async def test_inspect_model_cleans_up_after_loader_failure(client, tmp_path, monkeypatch):
    monkeypatch.setattr("src.config.settings.settings.upload_dir", str(tmp_path))

    response = await client.post(
        "/upload/inspect",
        files={"file": ("broken.pkl", b"not a pickle", "application/octet-stream")},
    )

    assert response.status_code == 422
    assert "load" in response.json()["detail"].lower()
    assert list(tmp_path.iterdir()) == []
