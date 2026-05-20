import hashlib
import json
import re
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from pydantic import ValidationError

from src.api.schemas import ModelUploadMetadata, ModelUploadResponse
from src.config.settings import settings
from src.model.loader import load_pickle_model

router = APIRouter()

_SAFE_FILENAME_REGEX = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _validate_filename(filename: str) -> None:
    if not filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "invalid_filename", "message": "filename is required"},
        )

    if Path(filename).name != filename or ".." in filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "invalid_filename", "message": "unsafe filename"},
        )

    if not _SAFE_FILENAME_REGEX.match(filename):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "invalid_filename", "message": "filename contains invalid characters"},
        )


@router.post("/upload", response_model=ModelUploadResponse)
async def upload_model(
    file: UploadFile = File(...),
    metadata: str = Form(...),
):
    """Upload and register a pickled classifier artifact."""
    try:
        parsed_metadata = ModelUploadMetadata.model_validate(json.loads(metadata))
    except (json.JSONDecodeError, ValidationError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"code": "invalid_metadata", "message": "metadata must be valid JSON object"},
        ) from exc

    filename = file.filename or ""
    _validate_filename(filename)

    extension = Path(filename).suffix.lower()
    if extension != ".pkl":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "invalid_extension", "message": "only .pkl files are accepted"},
        )

    file_bytes = await file.read()
    file_size = len(file_bytes)
    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    if file_size > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail={"code": "file_too_large", "message": f"file exceeds {settings.max_upload_size_mb} MB"},
        )

    model_id = hashlib.sha256(file_bytes).hexdigest()
    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    stored_filename = f"{model_id}.pkl"
    stored_path = upload_dir / stored_filename
    already_exists = stored_path.exists()
    try:
        with stored_path.open("xb") as file_obj:
            file_obj.write(file_bytes)
    except FileExistsError:
        already_exists = True

    _, model_type = load_pickle_model(stored_path)

    return ModelUploadResponse(
        model_id=model_id,
        filename=filename,
        stored_path=str(stored_path),
        size_bytes=file_size,
        model_type=model_type,
        already_exists=already_exists,
        metadata=parsed_metadata,
    )
