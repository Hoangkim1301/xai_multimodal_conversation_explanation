import json
import pickle
import struct
import zlib
from pathlib import Path

import pytest
import torch
from httpx import ASGITransport, AsyncClient
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

from src.api.app import app
from src.models import instance_store, loader, metadata as meta_module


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


def _make_test_png() -> bytes:
    """Create a minimal valid 2x2 RGB PNG."""
    def _chunk(ctype: bytes, data: bytes) -> bytes:
        c = ctype + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    sig = b'\x89PNG\r\n\x1a\n'
    ihdr = _chunk(b'IHDR', struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0))
    raw = b''
    for y in range(2):
        raw += b'\x00' + bytes([255, 0, 0]) * 2  # filter byte + red pixels
    idat = _chunk(b'IDAT', zlib.compress(raw))
    iend = _chunk(b'IEND', b'')
    return sig + ihdr + idat + iend


@pytest.fixture(autouse=True)
def reset_state(tmp_path, monkeypatch):
    loader.clear_registry()
    meta_module.clear()
    instance_store.clear()
    monkeypatch.setattr("src.config.settings.settings.instance_upload_dir", str(tmp_path / "instances"))
    monkeypatch.setattr("src.config.settings.settings.upload_dir", str(tmp_path))
    yield
    loader.clear_registry()
    meta_module.clear()
    instance_store.clear()


@pytest.fixture
def client():
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


@pytest.fixture
def mnist_model_bytes():
    path = (
        Path(__file__).resolve().parents[3]
        / "uploads_temp"
        / "picture_model"
        / "mnist_model_scripted.pt"
    )
    return path.read_bytes()


@pytest.fixture
def mnist_png_bytes():
    path = (
        Path(__file__).resolve().parents[3]
        / "uploads_temp"
        / "picture_model"
        / "mnist_digit_5.png"
    )
    return path.read_bytes()


# ---------------------------------------------------------------------------
# POST /upload/instance
# ---------------------------------------------------------------------------


async def test_upload_image(client):
    """Upload a valid PNG image, expect 200 with instance_id."""
    png_bytes = _make_test_png()
    response = await client.post(
        "/upload/instance",
        files={"file": ("test.png", png_bytes, "image/png")},
        data={"instance_type": "auto"},
    )
    assert response.status_code == 200
    body = response.json()
    assert "instance_id" in body
    assert body["type"] == "image"
    assert body["original_name"] == "test.png"


async def test_upload_text(client):
    """Upload a valid .txt file, expect 200 with instance_id."""
    response = await client.post(
        "/upload/instance",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
        data={"instance_type": "auto"},
    )
    assert response.status_code == 200
    body = response.json()
    assert "instance_id" in body
    assert body["type"] == "text"
    assert body["original_name"] == "notes.txt"


async def test_upload_text_explicit_type(client):
    """Upload a file with explicit instance_type=text."""
    response = await client.post(
        "/upload/instance",
        files={"file": ("data.csv", b"a,b\n1,2", "text/csv")},
        data={"instance_type": "text"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["type"] == "text"


async def test_upload_image_explicit_type(client):
    """Upload a file with explicit instance_type=image."""
    png_bytes = _make_test_png()
    response = await client.post(
        "/upload/instance",
        files={"file": ("test.jpg", png_bytes, "image/jpeg")},
        data={"instance_type": "image"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["type"] == "image"


async def test_upload_invalid_ext(client):
    """Upload a .exe file, expect 422."""
    response = await client.post(
        "/upload/instance",
        files={"file": ("malware.exe", b"bad data", "application/octet-stream")},
        data={"instance_type": "auto"},
    )
    assert response.status_code == 422


async def test_upload_invalid_type(client):
    """Upload with invalid instance_type value, expect 422."""
    response = await client.post(
        "/upload/instance",
        files={"file": ("test.txt", b"data", "text/plain")},
        data={"instance_type": "audio"},
    )
    assert response.status_code == 422


async def test_upload_oversized(client, monkeypatch):
    """Mock max_instance_mb to 0, upload a file, expect 413."""
    monkeypatch.setattr("src.config.settings.settings.max_instance_mb", 0)
    response = await client.post(
        "/upload/instance",
        files={"file": ("test.txt", b"any content", "text/plain")},
        data={"instance_type": "text"},
    )
    assert response.status_code == 413


async def test_upload_jpg(client):
    """Upload a .jpg file, expect 200 and type=image."""
    png_bytes = _make_test_png()
    response = await client.post(
        "/upload/instance",
        files={"file": ("photo.jpg", png_bytes, "image/jpeg")},
        data={"instance_type": "auto"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["type"] == "image"


async def test_upload_webp(client):
    """Upload a .webp file, expect 200 and type=image."""
    png_bytes = _make_test_png()
    response = await client.post(
        "/upload/instance",
        files={"file": ("photo.webp", png_bytes, "image/webp")},
        data={"instance_type": "auto"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["type"] == "image"


async def test_load_tensor(client, tmp_path):
    """Upload an image, then load_tensor(instance_id), verify 4D shape (1, C, H, W)."""
    png_bytes = _make_test_png()
    response = await client.post(
        "/upload/instance",
        files={"file": ("test.png", png_bytes, "image/png")},
        data={"instance_type": "auto"},
    )
    assert response.status_code == 200
    body = response.json()
    instance_id = body["instance_id"]

    tensor = instance_store.load_tensor(instance_id)
    assert tensor is not None
    assert tensor.dim() == 4
    assert tensor.shape[0] == 1  # batch dimension
    assert tensor.shape[1] == 3  # RGB channels
    assert tensor.shape[2] == 2  # height
    assert tensor.shape[3] == 2  # width


async def test_load_tensor_invalid_id():
    """load_tensor with non-existent ID should return None."""
    result = instance_store.load_tensor("nonexistent-id")
    assert result is None


async def test_load_tensor_with_mnist_preprocessing(client, mnist_png_bytes):
    response = await client.post(
        "/upload/instance",
        files={"file": ("mnist_digit_5.png", mnist_png_bytes, "image/png")},
        data={"instance_type": "auto"},
    )
    assert response.status_code == 200
    instance_id = response.json()["instance_id"]

    tensor = instance_store.load_tensor(
        instance_id,
        preprocessing={
            "color_mode": "grayscale",
            "size": [28, 28],
            "normalize_mean": [0.1307],
            "normalize_std": [0.3081],
        },
    )
    assert tensor is not None
    assert tuple(tensor.shape) == (1, 1, 28, 28)


async def test_load_instance_text(client):
    """Upload a text file, verify load_instance returns the text content."""
    content = b"hello from test"
    response = await client.post(
        "/upload/instance",
        files={"file": ("test.txt", content, "text/plain")},
        data={"instance_type": "auto"},
    )
    assert response.status_code == 200
    body = response.json()
    instance_id = body["instance_id"]

    result = instance_store.load_instance(instance_id)
    assert result == "hello from test"


class _MockImageCnn(torch.nn.Module):
    """Minimal CNN for image integration tests (module-level for pickle)."""
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 8, kernel_size=1)
        self.pool = torch.nn.AdaptiveAvgPool2d(1)
        self.fc = torch.nn.Linear(8, 3)
    def forward(self, x):
        x = self.conv(x)
        x = self.pool(x)
        return self.fc(x.view(x.size(0), -1))


async def test_upload_and_predict_image(client, tmp_path, monkeypatch):
    """Upload image → get_prediction with instance_id → returns predicted_label."""
    from src.models.loader import ModelRecord
    model = _MockImageCnn()
    model.eval()
    record = ModelRecord(
        model_id="test-img-model",
        path=tmp_path / "img_model.pkl",
        model=model,
        model_type="classifier",
        framework="pytorch",
        modality="image",
        n_classes=3,
        classes=["cat", "dog", "bird"],
    )
    loader.register(record)

    png_bytes = _make_test_png()
    response = await client.post(
        "/upload/instance",
        files={"file": ("test.png", png_bytes, "image/png")},
        data={"instance_type": "auto"},
    )
    assert response.status_code == 200
    instance_id = response.json()["instance_id"]

    from src.agent.tools.prediction.tool import get_prediction
    result = get_prediction.invoke({"instance": {"instance_id": instance_id}})
    assert "error" not in result, f"Error: {result.get('error')}"
    assert result["modality"] == "image"
    assert result["predicted_label"] in ("cat", "dog", "bird")


async def test_upload_and_local_expl_image(client, tmp_path, monkeypatch):
    """Upload image → get_local_explanation → returns heatmap_b64."""
    from src.models.loader import ModelRecord
    model = _MockImageCnn()
    model.eval()
    record = ModelRecord(
        model_id="test-img-model-2",
        path=tmp_path / "img_model.pkl",
        model=model,
        model_type="classifier",
        framework="pytorch",
        modality="image",
        n_classes=3,
        classes=["cat", "dog", "bird"],
    )
    loader.register(record)

    png_bytes = _make_test_png()
    response = await client.post(
        "/upload/instance",
        files={"file": ("test.png", png_bytes, "image/png")},
        data={"instance_type": "auto"},
    )
    assert response.status_code == 200
    instance_id = response.json()["instance_id"]

    from src.agent.tools.local_expl.tool import get_local_explanation
    result = get_local_explanation.invoke({"instance": {"instance_id": instance_id}})
    assert "error" not in result, f"Error: {result.get('error')}"


async def test_upload_and_predict_mnist_torchscript(
    client, mnist_model_bytes, mnist_png_bytes, tmp_path, monkeypatch
):
    monkeypatch.setattr("src.config.settings.settings.upload_dir", str(tmp_path))

    model_response = await client.post(
        "/upload",
        files={
            "file": (
                "mnist_model_scripted.pt",
                mnist_model_bytes,
                "application/octet-stream",
            )
        },
        data={"metadata": MNIST_METADATA_JSON},
    )
    assert model_response.status_code == 200
    assert model_response.json()["model_type"] == "classifier"

    image_response = await client.post(
        "/upload/instance",
        files={"file": ("mnist_digit_5.png", mnist_png_bytes, "image/png")},
        data={"instance_type": "auto"},
    )
    assert image_response.status_code == 200
    instance_id = image_response.json()["instance_id"]

    from src.agent.tools.prediction.tool import get_prediction

    result = get_prediction.invoke({"instance": {"instance_id": instance_id}})
    assert "error" not in result, f"Error: {result.get('error')}"
    assert result["modality"] == "image"
    assert result["predicted_label"] == "5"


async def test_store_evicts_oldest():
    """Verify LRU-like eviction when exceeding max instances."""
    small_max = 3
    instance_store._MAX_INSTANCES = small_max
    try:
        for i in range(5):
            record = instance_store.InstanceRecord(
                instance_id=str(i),
                instance_type="text",
                path=__file__,
                original_name=f"file{i}.txt",
                mime_type="text/plain",
            )
            instance_store.store(record)
        assert len(instance_store._INSTANCES) <= small_max
    finally:
        instance_store._MAX_INSTANCES = 50
        instance_store.clear()
