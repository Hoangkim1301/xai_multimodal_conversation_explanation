from fastapi import APIRouter, HTTPException

from src.api.schemas import ActivateResponse, DeleteResponse, ModelListResponse, ModelSummary
from src.models import loader, metadata as meta_module

router = APIRouter(prefix="/models", tags=["models"])


@router.get("", response_model=ModelListResponse)
async def list_models() -> ModelListResponse:
    """List all uploaded models with their metadata and active status."""
    active = loader.get_active()
    active_id = active.model_id if active else None

    summaries: list[ModelSummary] = []
    for record in loader.get_all():
        meta = meta_module.get(record.model_id)
        name = meta.name if meta else record.model_id
        feature_names = (
            [f.name for f in meta.dataset.feature_specs] if meta else []
        )
        summaries.append(
            ModelSummary(
                model_id=record.model_id,
                name=name,
                framework=record.framework,
                model_type=record.model_type,
                n_classes=record.n_classes,
                classes=record.classes,
                feature_names=feature_names,
                is_active=(record.model_id == active_id),
            )
        )

    return ModelListResponse(active_model_id=active_id, models=summaries)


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
