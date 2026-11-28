import json
import struct
import uuid
import zlib
from pathlib import Path

import pytest
import torch
from httpx import ASGITransport, AsyncClient
from src.api.app import app
from src.models import instance_store, loader
from src.models import metadata as meta_module


def _make_test_png() -> bytes:
    """Create a minimal valid 2x2 RGB PNG."""

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        c = ctype + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = _chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0))
    raw = b""
    for _ in range(2):
        raw += b"\x00" + bytes([255, 0, 0]) * 2  # filter byte + red pixels
    idat = _chunk(b"IDAT", zlib.compress(raw))
    iend = _chunk(b"IEND", b"")
    return sig + ihdr + idat + iend


@pytest.fixture(autouse=True)
def reset_state(tmp_path, monkeypatch):
    loader.clear_registry()
    meta_module.clear()
    instance_store.clear()
    monkeypatch.setattr(
        "src.config.settings.settings.instance_upload_dir", str(tmp_path / "instances")
    )
    monkeypatch.setattr("src.config.settings.settings.upload_dir", str(tmp_path))
    yield
    loader.clear_registry()
    meta_module.clear()
    instance_store.clear()


@pytest.fixture
def client():
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


@pytest.fixture
def mnist_png_bytes():
    path = (
        Path(__file__).resolve().parents[3] / "uploads_temp" / "picture_model" / "mnist_digit_5.png"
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


async def test_upload_oversized(client, monkeypatch, tmp_path):
    """Mock max_instance_mb to 0, upload a file, expect 413."""
    monkeypatch.setattr("src.config.settings.settings.max_instance_mb", 0)
    response = await client.post(
        "/upload/instance",
        files={"file": ("test.txt", b"any content", "text/plain")},
        data={"instance_type": "text"},
    )
    assert response.status_code == 413
    assert not list((tmp_path / "instances").glob("*"))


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

    tensor = instance_store.load_tensor(
        instance_id,
        {"size": [2, 2], "color_mode": "rgb", "resize_mode": "letterbox"},
    )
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
        preprocessing={"size": [2, 2], "color_mode": "rgb", "resize_mode": "letterbox"},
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
        preprocessing={"size": [2, 2], "color_mode": "rgb", "resize_mode": "letterbox"},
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


async def test_thread_attachment_replace_preview_and_remove(client):
    """A thread keeps only its latest image, exposes it, and removes it safely."""
    thread_id = str(uuid.uuid4())
    first = await client.post(
        "/upload/instance",
        files={"file": ("first.png", _make_test_png(), "image/png")},
        data={"thread_id": thread_id},
    )
    assert first.status_code == 200
    first_id = first.json()["instance_id"]

    second = await client.post(
        "/upload/instance",
        files={"file": ("second.png", _make_test_png(), "image/png")},
        data={"thread_id": thread_id},
    )
    assert second.status_code == 200
    second_id = second.json()["instance_id"]
    assert second.json()["thread_id"] == thread_id
    assert instance_store.get(first_id) is None
    assert instance_store.get(second_id) is not None

    metadata = await client.get(f"/threads/{thread_id}/instance")
    assert metadata.status_code == 200
    assert metadata.json()["instance_id"] == second_id
    assert metadata.json()["original_name"] == "second.png"

    content = await client.get(f"/threads/{thread_id}/instance/content")
    assert content.status_code == 200
    assert content.headers["content-type"] == "image/png"
    assert content.content == _make_test_png()

    deleted = await client.delete(f"/threads/{thread_id}/instance")
    assert deleted.status_code == 200
    assert deleted.json() == {"deleted": True}
    again = await client.delete(f"/threads/{thread_id}/instance")
    assert again.status_code == 200
    assert again.json() == {"deleted": False}
    assert (await client.get(f"/threads/{thread_id}/instance")).json() is None


async def test_thread_attachments_are_isolated_and_failed_replace_keeps_previous(client):
    first_thread = str(uuid.uuid4())
    second_thread = str(uuid.uuid4())
    first = await client.post(
        "/upload/instance",
        files={"file": ("one.png", _make_test_png(), "image/png")},
        data={"thread_id": first_thread},
    )
    second = await client.post(
        "/upload/instance",
        files={"file": ("two.png", _make_test_png(), "image/png")},
        data={"thread_id": second_thread},
    )
    assert first.status_code == 200
    assert second.status_code == 200

    failed = await client.post(
        "/upload/instance",
        files={"file": ("invalid.exe", b"not an image", "application/octet-stream")},
        data={"thread_id": first_thread},
    )
    assert failed.status_code == 422
    assert (await client.get(f"/threads/{first_thread}/instance")).json()[
        "instance_id"
    ] == first.json()["instance_id"]
    assert (await client.get(f"/threads/{second_thread}/instance")).json()[
        "instance_id"
    ] == second.json()["instance_id"]


async def test_thread_attachment_replace_does_not_rollback_after_promotion(client, monkeypatch):
    thread_id = str(uuid.uuid4())
    first = await client.post(
        "/upload/instance",
        files={"file": ("first.png", _make_test_png(), "image/png")},
        data={"thread_id": thread_id},
    )
    first_id = first.json()["instance_id"]

    persist_calls = 0

    def fail_on_second_persist():
        nonlocal persist_calls
        persist_calls += 1
        if persist_calls > 1:
            raise OSError("obsolete post-promotion persist")

    monkeypatch.setattr(instance_store, "_persist", fail_on_second_persist)
    second = await client.post(
        "/upload/instance",
        files={"file": ("second.png", _make_test_png(), "image/png")},
        data={"thread_id": thread_id},
    )

    assert second.status_code == 200
    second_id = second.json()["instance_id"]
    assert instance_store.get_for_thread(thread_id).instance_id == second_id
    assert instance_store.get(first_id) is None


async def test_thread_attachment_replace_keeps_new_record_when_old_cleanup_fails(
    client, monkeypatch
):
    thread_id = str(uuid.uuid4())
    first = await client.post(
        "/upload/instance",
        files={"file": ("first.png", _make_test_png(), "image/png")},
        data={"thread_id": thread_id},
    )
    first_id = first.json()["instance_id"]
    old_path = instance_store.get(first_id).path

    def fail_old_cleanup(_record):
        raise OSError("old cleanup failed")

    monkeypatch.setattr(instance_store, "_delete_record_file", fail_old_cleanup)
    second = await client.post(
        "/upload/instance",
        files={"file": ("second.png", _make_test_png(), "image/png")},
        data={"thread_id": thread_id},
    )

    assert second.status_code == 200
    second_id = second.json()["instance_id"]
    assert instance_store.get_for_thread(thread_id).instance_id == second_id
    assert instance_store.get(second_id) is not None
    assert old_path.exists()


async def test_thread_attachment_accepts_langgraph_uuid_v7(client):
    thread_id = "019f9e11-df89-7483-bda9-47d0a42cb8cf"
    response = await client.post(
        "/upload/instance",
        files={"file": ("image.png", _make_test_png(), "image/png")},
        data={"thread_id": thread_id},
    )
    assert response.status_code == 200
    assert response.json()["thread_id"] == thread_id


@pytest.mark.parametrize("thread_id", ["not-a-uuid", "019f9e11-df89-7483-bda9-47d0a42cb8"])
async def test_thread_attachment_rejects_invalid_thread_id(client, thread_id):
    response = await client.post(
        "/upload/instance",
        files={"file": ("image.png", _make_test_png(), "image/png")},
        data={"thread_id": thread_id},
    )
    assert response.status_code == 422
    assert (await client.get(f"/threads/{thread_id}/instance")).status_code == 422


async def test_legacy_registry_is_purged_on_load(tmp_path):
    instances_dir = instance_store.get_instances_dir()
    legacy_file = instances_dir / "legacy.png"
    legacy_file.write_bytes(_make_test_png())
    (instances_dir / "instances.json").write_text(
        json.dumps(
            {
                "latest_instance_id": "legacy-id",
                "instances": {
                    "legacy-id": {
                        "instance_id": "legacy-id",
                        "instance_type": "image",
                        "path": str(legacy_file),
                        "original_name": "legacy.png",
                        "mime_type": "image/png",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    instance_store.clear()

    assert instance_store.get_for_thread(str(uuid.uuid4())) is None
    assert not legacy_file.exists()
    registry = json.loads((instances_dir / "instances.json").read_text(encoding="utf-8"))
    assert registry == {"version": 2, "instances": {}, "thread_instances": {}}


def test_instance_store_refreshes_after_external_registry_update():
    thread_id = str(uuid.uuid4())
    instance_id = str(uuid.uuid4())

    assert instance_store.get_for_thread(thread_id) is None

    instances_dir = instance_store.get_instances_dir()
    image_path = instances_dir / f"{instance_id}.png"
    image_path.write_bytes(_make_test_png())
    (instances_dir / "instances.json").write_text(
        json.dumps(
            {
                "version": 2,
                "instances": {
                    instance_id: {
                        "instance_id": instance_id,
                        "instance_type": "image",
                        "path": str(image_path),
                        "original_name": "external.png",
                        "mime_type": "image/png",
                        "thread_id": thread_id,
                    }
                },
                "thread_instances": {thread_id: instance_id},
            }
        ),
        encoding="utf-8",
    )

    record = instance_store.get_for_thread(thread_id)

    assert record is not None
    assert record.instance_id == instance_id


async def test_thread_attachment_preserve_previous_serves_each_instance_and_deletes_all(client):
    """Per-turn uploads with preserve_previous=true keep older history URLs and clean up together."""
    thread_id = str(uuid.uuid4())
    other_thread_id = str(uuid.uuid4())

    first = await client.post(
        "/upload/instance",
        files={"file": ("first.png", _make_test_png(), "image/png")},
        data={"thread_id": thread_id, "preserve_previous": "true"},
    )
    assert first.status_code == 200
    first_id = first.json()["instance_id"]

    second_bytes = _make_test_png() + b"extra"
    second = await client.post(
        "/upload/instance",
        files={"file": ("second.png", second_bytes, "image/png")},
        data={"thread_id": thread_id, "preserve_previous": "true"},
    )
    assert second.status_code == 200
    second_id = second.json()["instance_id"]

    # Current active pointer moves to the latest uploaded image.
    latest = await client.get(f"/threads/{thread_id}/instance")
    assert latest.status_code == 200
    assert latest.json()["instance_id"] == second_id

    # Both turns' images remain servable at their own instance URLs.
    res1 = await client.get(f"/threads/{thread_id}/instances/{first_id}/content")
    res2 = await client.get(f"/threads/{thread_id}/instances/{second_id}/content")
    assert res1.status_code == 200
    assert res2.status_code == 200
    assert res2.content == second_bytes

    # Cross-thread lookup is rejected (404), invalid UUID is rejected (422).
    assert (
        await client.get(f"/threads/{other_thread_id}/instances/{first_id}/content")
    ).status_code == 404
    assert (
        await client.get(f"/threads/{thread_id}/instances/not-a-uuid/content")
    ).status_code == 422

    # Deleting the thread deletes ALL stored images owned by that thread.
    first_path = instance_store.get(first_id).path
    second_path = instance_store.get(second_id).path
    deleted = await client.delete(f"/threads/{thread_id}/instance")
    assert deleted.status_code == 200
    assert deleted.json() == {"deleted": True}
    assert not first_path.exists()
    assert not second_path.exists()
    assert instance_store.get(first_id) is None
    assert instance_store.get(second_id) is None
    assert (
        await client.get(f"/threads/{thread_id}/instances/{first_id}/content")
    ).status_code == 404
