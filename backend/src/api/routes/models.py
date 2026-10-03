from fastapi import APIRouter, HTTPException

from src.api.schemas import (
    ActivateResponse,
    DeleteResponse,
    ModelListResponse,
    ModelSummary,
    RenameRequest,
    RenameResponse,
)
from src.models import loader
from src.models import metadata as meta_module
from src.models.catalog import build_model_catalog

router = APIRouter(prefix="/models", tags=["models"])


@router.get("", response_model=ModelListResponse)
async def list_models() -> ModelListResponse:
    """List all uploaded models with their metadata and active status."""
    summaries = [ModelSummary(**entry) for entry in build_model_catalog()]

    return ModelListResponse(models=summaries)


@router.post("/{model_id}/activate", response_model=ActivateResponse)
async def activate_model(model_id: str) -> ActivateResponse:
    """Set a different uploaded model as the active model."""
    success = loader.set_active(model_id)
    if not success:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_id}' not found. Upload it first.",
        )
    return ActivateResponse(model_id=model_id, is_active=True)


@router.post("/{model_id}/rename", response_model=RenameResponse)
async def rename_model(model_id: str, body: RenameRequest) -> RenameResponse:
    """Rename an uploaded model."""
    from pathlib import Path

    from src.config.settings import settings

    name = body.name.strip()
    if not name:
        raise HTTPException(status_code=422, detail="Name must not be empty")

    record = loader.get_by_id(model_id)
    if record is None:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_id}' not found.",
        )

    meta = meta_module.get(model_id)
    if meta is None:
        raise HTTPException(
            status_code=400,
            detail="Model has no metadata — cannot rename",
        )

    meta.name = name
    meta_module.store(model_id, meta)
    loader.save_registry(Path(settings.upload_dir))
    return RenameResponse(model_id=model_id, name=name)


@router.delete("/{model_id}", response_model=DeleteResponse)
async def delete_model(model_id: str) -> DeleteResponse:
    """Delete a model from the registry and remove its .pkl file from disk."""
    success = loader.delete_model(model_id)
    if not success:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_id}' not found.",
        )
    return DeleteResponse(model_id=model_id, deleted=True)
