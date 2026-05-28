from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from src.api.schemas import UploadResponse
from src.config.settings import settings
from src.models import loader, metadata as meta_module
from src.models.metadata import ModelMetadata

router = APIRouter()

_ALLOWED_EXTENSION = ".pkl"


@router.post("/upload", response_model=UploadResponse)
async def upload_model(
    file: UploadFile = File(...),
    metadata: str = Form(...),          # JSON string from MetadataForm
) -> UploadResponse:
    """Upload a .pkl classifier and its dataset/model metadata.

    Security note: .pkl files execute arbitrary Python on load.
    Only upload files you trust.
    """
    # --- Validate extension ---
    filename = file.filename or ""
    if not filename.lower().endswith(_ALLOWED_EXTENSION):
        raise HTTPException(status_code=422, detail="Only .pkl files are accepted")

    # --- Sanitise filename — no path traversal ---
    safe_name = Path(filename).name
    if not safe_name or safe_name != Path(safe_name).name or ".." in safe_name:
        raise HTTPException(status_code=422, detail="Invalid filename")

    # --- Read and check size ---
    content = await file.read()
    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {settings.max_upload_size_mb} MB",
        )

    # --- Parse metadata ---
    try:
        model_metadata = ModelMetadata.model_validate_json(metadata)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid metadata: {exc}") from exc

    # --- Persist to disk ---
    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / safe_name
    dest.write_bytes(content)

    # --- Load and register ---
    try:
        record = loader.load_model(dest)
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(
            status_code=422, detail=f"Failed to load model: {exc}"
        ) from exc

    loader.register(record)
    meta_module.store(record.model_id, model_metadata)

    return UploadResponse(
        model_id=record.model_id,
        model_type=record.model_type,
        framework=record.framework,
        n_classes=record.n_classes,
        classes=record.classes,
        feature_names=[f.name for f in model_metadata.dataset.feature_specs],
    )
