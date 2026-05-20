import io
import json
import pickle
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

from src.api.app import create_app
from src.config.settings import settings


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "upload_dir", str(tmp_path / "uploads"))
    monkeypatch.setattr(settings, "max_upload_size_mb", 1)
    return TestClient(create_app())


def _build_pickled_classifier() -> bytes:
    data = load_iris()
    model = LogisticRegression(max_iter=200)
    model.fit(data.data, data.target)
    return pickle.dumps(model)


def test_upload_happy_path_persists_and_returns_model_record(client: TestClient):
    payload = _build_pickled_classifier()
    metadata = {"model_name": "iris-logreg", "target_name": "species"}

    response = client.post(
        "/upload",
        files={"file": ("iris.pkl", io.BytesIO(payload), "application/octet-stream")},
        data={"metadata": json.dumps(metadata)},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "iris.pkl"
    assert body["metadata"] == metadata
    assert body["model_type"] == "sklearn_classifier"
    assert body["already_exists"] is False
    assert len(body["model_id"]) == 64
    stored_path = Path(body["stored_path"])
    assert stored_path.exists()
    assert stored_path.read_bytes() == payload


def test_upload_rejects_invalid_extension(client: TestClient):
    metadata = {"model_name": "bad", "target_name": "y"}

    response = client.post(
        "/upload",
        files={"file": ("model.txt", io.BytesIO(b"not a pickle"), "text/plain")},
        data={"metadata": json.dumps(metadata)},
    )

    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "invalid_extension"


def test_upload_marks_duplicate_uploads(client: TestClient):
    payload = _build_pickled_classifier()
    metadata = {"model_name": "iris-logreg", "target_name": "species"}

    first = client.post(
        "/upload",
        files={"file": ("iris.pkl", io.BytesIO(payload), "application/octet-stream")},
        data={"metadata": json.dumps(metadata)},
    )
    second = client.post(
        "/upload",
        files={"file": ("iris.pkl", io.BytesIO(payload), "application/octet-stream")},
        data={"metadata": json.dumps(metadata)},
    )

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["model_id"] == second.json()["model_id"]
    assert first.json()["already_exists"] is False
    assert second.json()["already_exists"] is True


def test_upload_rejects_oversized_file(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "max_upload_size_mb", 0)
    metadata = {"model_name": "too-big", "target_name": "y"}

    response = client.post(
        "/upload",
        files={"file": ("large.pkl", io.BytesIO(b"x"), "application/octet-stream")},
        data={"metadata": json.dumps(metadata)},
    )

    assert response.status_code == 413
    assert response.json()["detail"]["code"] == "file_too_large"


def test_upload_requires_metadata(client: TestClient):
    payload = _build_pickled_classifier()

    response = client.post(
        "/upload",
        files={"file": ("iris.pkl", io.BytesIO(payload), "application/octet-stream")},
    )

    assert response.status_code == 422


def test_health_route_still_available(client: TestClient):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
