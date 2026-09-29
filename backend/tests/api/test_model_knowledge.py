import pytest
from httpx import ASGITransport, AsyncClient

from src.api.app import app
from src.models import knowledge_store, loader
from src.models.loader import ModelRecord


@pytest.fixture(autouse=True)
def reset_models():
    loader.clear_registry()
    yield
    loader.clear_registry()


@pytest.fixture
def client():
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


@pytest.fixture
def two_models(tmp_path, monkeypatch):
    monkeypatch.setattr("src.config.settings.settings.upload_dir", str(tmp_path))
    records = []
    for model_id in ("model-a", "model-b"):
        record = ModelRecord(
            model_id=model_id,
            path=tmp_path / f"{model_id}.pkl",
            model=None,
            model_type="classifier",
            framework="test",
            modality="tabular",
            n_classes=2,
            classes=["no", "yes"],
        )
        loader.register(record)
        records.append(record)
    return records


async def _post_document(client, model_id, filename, content=b"model notes"):
    return await client.post(
        f"/models/{model_id}/knowledge",
        files={"file": (filename, content, "text/plain")},
    )


async def test_model_knowledge_lifecycle_is_model_scoped(client, two_models):
    first, second = two_models

    response = await _post_document(client, first.model_id, "guide.md")
    assert response.status_code == 201
    assert response.json() == {
        "model_id": first.model_id,
        "filename": "guide.md",
        "uploaded": True,
    }
    response = await _post_document(client, second.model_id, "only-b.txt", b"other model")
    assert response.status_code == 201

    first_list = await client.get(f"/models/{first.model_id}/knowledge")
    second_list = await client.get(f"/models/{second.model_id}/knowledge")
    assert first_list.json()["documents"] == ["guide.md"]
    assert second_list.json()["documents"] == ["only-b.txt"]

    response = await client.delete(f"/models/{first.model_id}/knowledge/guide.md")
    assert response.status_code == 200
    assert response.json()["deleted"] is True
    await _post_document(client, first.model_id, "guide.md")

    response = await client.delete(f"/models/{first.model_id}")
    assert response.status_code == 200
    assert knowledge_store.list_documents(first.model_id) == []
    assert knowledge_store.list_documents(second.model_id) == ["only-b.txt"]


@pytest.mark.parametrize(
    ("filename", "content", "expected_status"),
    [
        ("../escape.md", b"x", 422),
        ("..\\escape.md", b"x", 422),
        ("data.csv", b"x", 422),
        ("invalid.md", b"\xff", 422),
        ("large.txt", b"x" * (1024 * 1024 + 1), 413),
    ],
    ids=["posix-traversal", "windows-traversal", "extension", "utf8", "size"],
)
async def test_invalid_model_knowledge_uploads(
    client, two_models, filename, content, expected_status
):
    response = await _post_document(client, two_models[0].model_id, filename, content)
    assert response.status_code == expected_status


async def test_oversized_chunked_upload_stops_before_consuming_the_remaining_body(
    client, two_models
):
    boundary = "knowledge-boundary"
    header = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="large.txt"\r\n'
        "Content-Type: text/plain\r\n\r\n"
    ).encode()
    remaining_body_consumed = False

    async def body_stream():
        nonlocal remaining_body_consumed
        yield header + b"x" * (1024 * 1024 + 64 * 1024)
        remaining_body_consumed = True
        yield f"\r\n--{boundary}--\r\n".encode()

    response = await client.post(
        f"/models/{two_models[0].model_id}/knowledge",
        content=body_stream(),
        headers={"content-type": f"multipart/form-data; boundary={boundary}"},
    )

    assert response.status_code == 413
    assert remaining_body_consumed is False


@pytest.mark.parametrize("filename", ["C:notes.md", "D:notes.md", "guide.md:stream"])
def test_document_names_reject_windows_drives_and_alternate_streams(filename):
    with pytest.raises(ValueError, match="safe basename"):
        knowledge_store._validate_filename(filename)


async def test_duplicate_and_document_count_limits_are_case_insensitive(client, two_models):
    model_id = two_models[0].model_id
    assert (await _post_document(client, model_id, "Guide.md")).status_code == 201
    assert (await _post_document(client, model_id, "guide.MD")).status_code == 409

    for index in range(2, 21):
        response = await _post_document(client, model_id, f"doc-{index}.txt")
        assert response.status_code == 201
    response = await _post_document(client, model_id, "twenty-first.txt")
    assert response.status_code == 409


async def test_unknown_model_and_cleanup_failure_are_reported(client, two_models, monkeypatch):
    unknown = "not-registered"
    assert (await client.get(f"/models/{unknown}/knowledge")).status_code == 404
    assert (await _post_document(client, unknown, "guide.txt")).status_code == 404

    model = two_models[0]
    await _post_document(client, model.model_id, "guide.txt")

    def fail_cleanup(_model_id):
        raise OSError("storage unavailable")

    monkeypatch.setattr(knowledge_store, "delete_model_documents", fail_cleanup)
    response = await client.delete(f"/models/{model.model_id}")
    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Could not complete model deletion; the model or some associated files may remain."
    )
    assert loader.get_by_id(model.model_id) is model
