from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile, status

from src.api.schemas import (
    ActivateResponse,
    DeleteResponse,
    ModelKnowledgeDeleteResponse,
    ModelKnowledgeListResponse,
    ModelKnowledgeUploadResponse,
    ModelListResponse,
    ModelSummary,
    RenameRequest,
    RenameResponse,
)
from src.config.settings import settings
from src.models import knowledge_store, loader
from src.models import metadata as meta_module
from src.models.catalog import build_model_catalog

router = APIRouter(prefix="/models", tags=["models"])


def _require_model(model_id: str) -> None:
    if loader.get_by_id(model_id) is None:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found.")


@router.get("", response_model=ModelListResponse)
async def list_models() -> ModelListResponse:
    """List all uploaded models with their metadata and active status."""
    summaries = [
        ModelSummary(**entry)
        for entry in build_model_catalog()
    ]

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
    try:
        success = loader.delete_model(model_id)
    except OSError as exc:
        raise HTTPException(
            status_code=500,
            detail="Could not complete model deletion; the model or some associated files may remain.",
        ) from exc
    if not success:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_id}' not found.",
        )
    return DeleteResponse(model_id=model_id, deleted=True)


@router.get(
    "/{model_id}/knowledge",
    response_model=ModelKnowledgeListResponse,
)
async def list_model_knowledge(model_id: str) -> ModelKnowledgeListResponse:
    """List documentation filenames attached to a registered model."""
    _require_model(model_id)
    return ModelKnowledgeListResponse(
        model_id=model_id,
        documents=knowledge_store.list_documents(model_id),
    )


@router.post(
    "/{model_id}/knowledge",
    response_model=ModelKnowledgeUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_model_knowledge(
    model_id: str,
    file: UploadFile = File(...),  # noqa: B008
) -> ModelKnowledgeUploadResponse:
    """Attach one small UTF-8 Markdown or text document to a registered model."""
    _require_model(model_id)
    filename = file.filename or ""
    content_bytes = await file.read(knowledge_store.MAX_DOCUMENT_BYTES + 1)
    if len(content_bytes) > knowledge_store.MAX_DOCUMENT_BYTES:
        raise HTTPException(status_code=413, detail="Document exceeds the 1 MiB limit.")
    try:
        content = content_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=422, detail="Document must be valid UTF-8 text.") from exc

    try:
        knowledge_store.save_document(model_id, filename, content)
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ModelKnowledgeUploadResponse(
        model_id=model_id,
        filename=filename,
        uploaded=True,
    )


@router.delete(
    "/{model_id}/knowledge/{filename}",
    response_model=ModelKnowledgeDeleteResponse,
)
async def delete_model_knowledge(
    model_id: str,
    filename: str,
) -> ModelKnowledgeDeleteResponse:
    """Remove one documentation file from a registered model."""
    _require_model(model_id)
    try:
        deleted = knowledge_store.delete_document(model_id, filename)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail="Could not remove the document.") from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="Knowledge document not found.")
    return ModelKnowledgeDeleteResponse(
        model_id=model_id,
        filename=filename,
        deleted=True,
    )
