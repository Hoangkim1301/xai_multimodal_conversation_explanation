"""Document RAG HTTP routes (``/rag/...``). The API app mounts this router only when the RAG plugin
is enabled and loaded (``plugin.py`` carries it as ``Plugin.routes``). It never runs in the
LangGraph server.

Flow: ``POST /rag/uploads`` stores the bytes and returns a job. ``POST
/rag/uploads/{id}/estimate`` shows pages and VLM calls. The job starts on ``POST
/rag/uploads/{id}/confirm`` or at upload with ``confirm=true``. Progress comes from
``GET /rag/jobs/{id}``; ``POST /rag/jobs/{id}/cancel`` stops it with nothing written.
"""

from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Response, UploadFile

from src.config.settings import settings
from src.rag import service
from src.rag.core.ingest import ParserUnavailable
from src.rag.core.types import GLOBAL_LABEL, Scope
from src.rag.jobs import JobConflict, JobNotFound, get_manager
from src.rag.uploads import UploadRejected, read_bounded, validate_upload

router = APIRouter(prefix="/rag", tags=["rag"])


def _parse_scope(raw: str) -> Scope:
    value = (raw or "").strip()
    if value in ("", GLOBAL_LABEL):
        return Scope.global_only()
    try:
        scope = Scope.for_model(value)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    from src.models import loader

    if loader.get_by_id(value) is None:
        raise HTTPException(status_code=422, detail=f"Unknown model id '{value}'.")
    return scope


def _job_call(action, *args: Any) -> Any:
    try:
        return action(*args)
    except JobNotFound as exc:
        raise HTTPException(status_code=404, detail="Unknown job.") from exc
    except JobConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/uploads", status_code=202)
async def upload_document(
    file: UploadFile = File(...),  # noqa: B008
    scope: str = Form("global"),
    confirm: bool = Form(False),  # noqa: FBT001 - form field
) -> dict:
    """Store a .pdf, .md or .txt file and return its job. Ingestion starts at confirmation."""
    scope_value = _parse_scope(scope)
    max_bytes = settings.rag_max_upload_mb * 1024 * 1024
    try:
        raw = await read_bounded(file, max_bytes)
        upload = validate_upload(file.filename or "", raw, max_bytes)
    except UploadRejected as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    manager = get_manager()
    job = manager.create(
        name=upload.name, kind=upload.kind, scope=scope_value, content=upload.content
    )
    if confirm:
        job = manager.confirm(job["job_id"])
    return job


@router.post("/uploads/{job_id}/estimate")
def estimate_upload(job_id: str) -> dict:
    """Pages and VLM calls (PDF) or chunk count (md, txt), before anything is ingested."""
    name, content = _job_call(get_manager().content_for_estimate, job_id)
    try:
        return service.estimate_content(name, content)
    except ParserUnavailable as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/uploads/{job_id}/confirm", status_code=202)
def confirm_upload(job_id: str) -> dict:
    return _job_call(get_manager().confirm, job_id)


@router.get("/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    return _job_call(get_manager().get, job_id)


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict:
    return _job_call(get_manager().cancel, job_id)


@router.get("/documents")
def list_documents() -> dict:
    try:
        documents = service.list_documents()
    except service.RagUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {
        "documents": [
            {
                "document_id": doc.document_id,
                "name": doc.name,
                "scope": doc.scope,
                "chunks": doc.chunks,
                "status": "indexed",
            }
            for doc in documents
        ]
    }


@router.delete("/documents/{document_id}", status_code=204)
def delete_document(document_id: str) -> Response:
    try:
        deleted = service.delete_document(document_id)
    except service.RagUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="Unknown document.")
    return Response(status_code=204)
