import tempfile
import uuid
from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from src.api.schemas import (
    InstanceUploadResponse,
    ThreadInstanceDeleteResponse,
    ThreadInstanceResponse,
)
from src.api.upload_helpers import copy_upload_file
from src.models import instance_store
from src.models.instance_store import InstanceRecord

router = APIRouter()

ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
ALLOWED_TEXT_EXTENSIONS = {".txt", ".csv"}


def _validate_uuid(value: str | None, field_name: str) -> str | None:
    if value is None:
        return None
    try:
        parsed = UUID(value)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"{field_name} must be a valid UUID") from exc
    return str(parsed)


def _validate_thread_id(thread_id: str | None) -> str | None:
    return _validate_uuid(thread_id, "thread_id")


def _thread_instance_response(thread_id: str, record: InstanceRecord) -> ThreadInstanceResponse:
    return ThreadInstanceResponse(
        instance_id=record.instance_id,
        type=record.instance_type,
        original_name=record.original_name,
        mime_type=record.mime_type,
        content_url=f"/threads/{thread_id}/instance/content",
    )


@router.post("/upload/instance", response_model=InstanceUploadResponse)
async def upload_instance(
    file: UploadFile = File(...),  # noqa: B008 — FastAPI request-field declaration.
    instance_type: str = Form("auto"),
    thread_id: str | None = Form(None),
    preserve_previous: bool = Form(False),
) -> InstanceUploadResponse:
    """Upload an image/text instance, optionally replacing a thread attachment."""
    owner_thread_id = _validate_thread_id(thread_id)
    filename = file.filename or "unknown"
    ext = Path(filename).suffix.lower()

    if instance_type == "auto":
        if ext in ALLOWED_IMAGE_EXTENSIONS:
            instance_type = "image"
        elif ext in ALLOWED_TEXT_EXTENSIONS:
            instance_type = "text"
        else:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Unrecognized file type '{ext}'. Allowed: image "
                    f"({', '.join(sorted(ALLOWED_IMAGE_EXTENSIONS))}) or text "
                    f"({', '.join(sorted(ALLOWED_TEXT_EXTENSIONS))})."
                ),
            )
    elif instance_type not in ("image", "text"):
        raise HTTPException(
            status_code=422, detail="instance_type must be 'image', 'text', or 'auto'"
        )

    from src.config.settings import settings

    safe_name = Path(filename).name
    upload_dir = instance_store.get_instances_dir()
    instance_id = str(uuid.uuid4())
    dest = upload_dir / f"{instance_id}{ext}"
    temp_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=".instance-",
            suffix=ext,
            dir=upload_dir,
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
        await copy_upload_file(
            file,
            temp_path,
            settings.max_instance_mb * 1024 * 1024,
            f"File exceeds max size of {settings.max_instance_mb} MB",
        )
        temp_path.replace(dest)
        temp_path = None
        record = InstanceRecord(
            instance_id=instance_id,
            instance_type=instance_type,
            path=dest,
            original_name=safe_name,
            mime_type=file.content_type or "application/octet-stream",
            thread_id=owner_thread_id,
        )
        if owner_thread_id is None:
            instance_store.store(record)
        else:
            instance_store.replace_for_thread(record, keep_previous=preserve_previous)
    except OSError as exc:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail="Could not store uploaded instance") from exc
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

    return InstanceUploadResponse(
        instance_id=instance_id,
        type=instance_type,
        original_name=safe_name,
        thread_id=owner_thread_id,
    )


@router.get(
    "/threads/{thread_id}/instance",
    response_model=ThreadInstanceResponse | None,
)
async def get_thread_instance(thread_id: str) -> ThreadInstanceResponse | None:
    """Return a thread's current attachment, if it has one."""
    normalized_thread_id = _validate_thread_id(thread_id)
    record = instance_store.get_for_thread(normalized_thread_id)
    if record is None:
        return None
    return _thread_instance_response(normalized_thread_id, record)


@router.get("/threads/{thread_id}/instance/content")
async def get_thread_instance_content(thread_id: str) -> FileResponse:
    """Serve only the current attachment for one thread, for composer preview."""
    normalized_thread_id = _validate_thread_id(thread_id)
    record = instance_store.get_for_thread(normalized_thread_id)
    if record is None:
        raise HTTPException(status_code=404, detail="No attachment found for this chat")
    return FileResponse(
        record.path,
        media_type=record.mime_type,
        filename=record.original_name,
    )


@router.get("/threads/{thread_id}/instances/{instance_id}/content")
async def get_thread_instance_item_content(thread_id: str, instance_id: str) -> FileResponse:
    """Serve a specific stored attachment belonging to one chat thread."""
    normalized_thread_id = _validate_thread_id(thread_id)
    normalized_instance_id = _validate_uuid(instance_id, "instance_id")
    record = instance_store.get_for_thread_by_id(normalized_thread_id, normalized_instance_id)
    if record is None:
        raise HTTPException(status_code=404, detail="No attachment found for this chat")
    return FileResponse(
        record.path,
        media_type=record.mime_type,
        filename=record.original_name,
    )


@router.delete("/threads/{thread_id}/instance", response_model=ThreadInstanceDeleteResponse)
async def delete_thread_instance(thread_id: str) -> ThreadInstanceDeleteResponse:
    """Delete a chat's active attachment. Repeated deletion is safe."""
    normalized_thread_id = _validate_thread_id(thread_id)
    try:
        deleted = instance_store.delete_for_thread(normalized_thread_id)
    except OSError as exc:
        raise HTTPException(status_code=500, detail="Could not delete chat attachment") from exc
    return ThreadInstanceDeleteResponse(deleted=deleted)
