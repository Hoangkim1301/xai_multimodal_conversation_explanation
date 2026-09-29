"""Request middleware for model-knowledge upload limits."""

from fastapi import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from src.models.knowledge_store import MAX_DOCUMENT_BYTES

MAX_MULTIPART_OVERHEAD_BYTES = 64 * 1024
MAX_MODEL_KNOWLEDGE_REQUEST_BYTES = MAX_DOCUMENT_BYTES + MAX_MULTIPART_OVERHEAD_BYTES


class ModelKnowledgeUploadLimitMiddleware:
    """Stop oversized model-document bodies before multipart parsing spools them."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if not _is_model_knowledge_upload(scope):
            await self.app(scope, receive, send)
            return

        received_bytes = 0

        async def limited_receive() -> Message:
            nonlocal received_bytes
            message = await receive()
            if message["type"] == "http.request":
                received_bytes += len(message.get("body", b""))
                if received_bytes > MAX_MODEL_KNOWLEDGE_REQUEST_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="Model-document upload request exceeds the size limit.",
                    )
            return message

        await self.app(scope, limited_receive, send)


def _is_model_knowledge_upload(scope: Scope) -> bool:
    if scope["type"] != "http" or scope["method"] != "POST":
        return False
    path_parts = scope["path"].strip("/").split("/")
    return len(path_parts) == 3 and path_parts[0] == "models" and path_parts[2] == "knowledge"
