import uuid
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from src.api.schemas import InstanceUploadResponse
from src.config.settings import settings
from src.models import instance_store
from src.models.instance_store import InstanceRecord

router = APIRouter()

ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
ALLOWED_TEXT_EXTENSIONS = {".txt", ".csv"}
MAX_BYTES = settings.max_instance_mb * 1024 * 1024


@router.post("/upload/instance", response_model=InstanceUploadResponse)
async def upload_instance(
    file: UploadFile = File(...),
    instance_type: str = Form("auto"),
) -> InstanceUploadResponse:
    """Upload an image or text instance for model inference/explanation."""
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
                detail=f"Unrecognized file type '{ext}'. Allowed: image ({', '.join(sorted(ALLOWED_IMAGE_EXTENSIONS))}) "
                       f"or text ({', '.join(sorted(ALLOWED_TEXT_EXTENSIONS))}).",
            )
    elif instance_type not in ("image", "text"):
        raise HTTPException(status_code=422, detail="instance_type must be 'image', 'text', or 'auto'")

    content = await file.read()
    if len(content) > MAX_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds max size of {settings.max_instance_mb} MB",
        )

    safe_name = Path(filename).name
    upload_dir = Path(settings.instance_upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)

    instance_id = str(uuid.uuid4())
    dest = upload_dir / f"{instance_id}{ext}"
    dest.write_bytes(content)

    mime_type = file.content_type or "application/octet-stream"
    record = InstanceRecord(
        instance_id=instance_id,
        instance_type=instance_type,
        path=dest,
        original_name=safe_name,
        mime_type=mime_type,
    )
    instance_store.store(record)

    return InstanceUploadResponse(
        instance_id=instance_id,
        type=instance_type,
        original_name=safe_name,
    )
