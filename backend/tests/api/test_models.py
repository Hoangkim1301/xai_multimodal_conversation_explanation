import json
import pickle

import pytest
from httpx import ASGITransport, AsyncClient
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

from src.api.app import app
from src.models import loader, metadata as meta_module
from src.models.loader import ModelRecord
from src.models.metadata import DatasetMetadata, FeatureSpec, ModelMetadata


@pytest.fixture(autouse=True)
def reset_state():
    loader.clear_registry()
    meta_module.clear()
    yield
    loader.clear_registry()
    meta_module.clear()


@pytest.fixture
def client():
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


@pytest.fixture
def two_models(tmp_path):
    """Register two classifier models and return their records."""
    X, y = load_iris(return_X_y=True)
    records = []
    for i in range(2):
        clf = DecisionTreeClassifier(max_depth=2).fit(X, y)
        path = tmp_path / f"model_{i}.pkl"
        path.write_bytes(pickle.dumps(clf))
        record = loader.load_model(path)
        loader.register(record)
        meta = ModelMetadata(
            name=f"Model {i}",
            dataset=DatasetMetadata(name="Iris"),
        )
        meta_module.store(record.model_id, meta)
        records.append(record)
    return records


# ---------------------------------------------------------------------------
# GET /models
# ---------------------------------------------------------------------------


async def test_list_models_empty(client):
    response = await client.get("/models")
    assert response.status_code == 200
    body = response.json()
    assert body["models"] == []
    assert body["active_model_id"] is None


async def test_list_models_after_upload(client, two_models):
    response = await client.get("/models")
    assert response.status_code == 200
    body = response.json()
    assert len(body["models"]) == 2
    active_count = sum(1 for m in body["models"] if m["is_active"])
    assert active_count == 1


async def test_list_models_active_is_last_uploaded(client, two_models):
    response = await client.get("/models")
    body = response.json()
    # Last registered model should be active
    assert body["active_model_id"] == two_models[-1].model_id
    active = next(m for m in body["models"] if m["is_active"])
    assert active["model_id"] == two_models[-1].model_id


# ---------------------------------------------------------------------------
# POST /models/{model_id}/activate
# ---------------------------------------------------------------------------


async def test_activate_switches_active_model(client, two_models):
    first_id = two_models[0].model_id
    response = await client.post(f"/models/{first_id}/activate")
    assert response.status_code == 200
    assert response.json()["is_active"] is True

    list_response = await client.get("/models")
    body = list_response.json()
    assert body["active_model_id"] == first_id


async def test_activate_nonexistent_returns_404(client):
    response = await client.post("/models/nonexistent-id/activate")
    assert response.status_code == 404
