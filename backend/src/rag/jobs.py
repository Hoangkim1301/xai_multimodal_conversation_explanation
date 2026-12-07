"""In-memory ingestion jobs: a bounded thread pool that runs ``service.ingest_content``.

Jobs run in the FastAPI process, never in the LangGraph server, so a slow parse or embed does
not hold a chat turn. State lives in this process only: a restart drops every job (documents
already stored are kept; a job that was running is simply gone). Jobs awaiting confirmation keep
their bytes until they are confirmed or cancelled, so a forgotten upload stays in memory.
"""

from __future__ import annotations

import logging
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from src.config.settings import settings
from src.rag.core.ingest import IngestCancelled, IngestProgress, IngestResult
from src.rag.core.types import Scope

logger = logging.getLogger(__name__)

AWAITING = "awaiting_confirmation"
QUEUED = "queued"
RUNNING = "running"
DONE = "done"
FAILED = "failed"
CANCELLED = "cancelled"
FINISHED = frozenset({DONE, FAILED, CANCELLED})
_KEEP_FINISHED = 200

IngestFn = Callable[..., IngestResult]


class JobNotFound(KeyError):
    """No job with that id (never created, or dropped after a restart)."""


class JobConflict(Exception):
    """The job is not in a state that allows the requested action."""


@dataclass
class Job:
    job_id: str
    name: str
    kind: str
    scope: Scope
    size_bytes: int
    status: str = AWAITING
    progress: IngestProgress | None = None
    document_id: str | None = None
    chunks: int | None = None
    error: str | None = None
    cancel_requested: bool = False
    content: bytes | None = None

    def to_dict(self) -> dict[str, Any]:
        progress = self.progress
        return {
            "job_id": self.job_id,
            "name": self.name,
            "kind": self.kind,
            "scope": self.scope.storage_label,
            "size_bytes": self.size_bytes,
            "status": self.status,
            "progress": {
                "stage": progress.stage if progress else None,
                "pages_done": progress.pages_done if progress else None,
                "pages_total": progress.pages_total if progress else None,
                "chunks_done": progress.chunks_done if progress else 0,
                "chunks_total": progress.chunks_total if progress else 0,
            },
            "document_id": self.document_id,
            "chunks": self.chunks,
            "error": self.error,
        }


class JobManager:
    """Holds jobs and runs confirmed ones on ``workers`` threads (bounded concurrency)."""

    def __init__(self, ingest: IngestFn, *, workers: int) -> None:
        self._ingest = ingest
        self._pool = ThreadPoolExecutor(
            max_workers=max(1, workers), thread_name_prefix="rag-ingest"
        )
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def create(self, *, name: str, kind: str, scope: Scope, content: bytes) -> dict[str, Any]:
        job = Job(
            job_id=uuid.uuid4().hex,
            name=name,
            kind=kind,
            scope=scope,
            size_bytes=len(content),
            content=content,
        )
        with self._lock:
            self._jobs[job.job_id] = job
            self._prune_finished()
            return job.to_dict()

    def get(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            return self._require(job_id).to_dict()

    def content_for_estimate(self, job_id: str) -> tuple[str, bytes]:
        """Name and bytes of a job that is still awaiting confirmation."""
        with self._lock:
            job = self._require(job_id)
            if job.status != AWAITING or job.content is None:
                raise JobConflict(
                    f"Job is {job.status}; only a job awaiting confirmation can be estimated."
                )
            return job.name, job.content

    def confirm(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._require(job_id)
            if job.status != AWAITING:
                raise JobConflict(
                    f"Job is {job.status}; only a job awaiting confirmation can start."
                )
            job.status = QUEUED
            snapshot = job.to_dict()
        self._pool.submit(self._run, job_id)
        return snapshot

    def cancel(self, job_id: str) -> dict[str, Any]:
        """Stop a job. Before it starts it is cancelled at once; a running job stops at its next
        checkpoint and writes nothing (ingest is all-or-nothing per document)."""
        with self._lock:
            job = self._require(job_id)
            if job.status in FINISHED:
                raise JobConflict(f"Job is already {job.status}.")
            job.cancel_requested = True
            if job.status == AWAITING:
                job.status = CANCELLED
                job.content = None
            return job.to_dict()

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    def _run(self, job_id: str) -> None:
        with self._lock:
            job = self._require(job_id)
            if job.cancel_requested:
                job.status = CANCELLED
                job.content = None
                return
            job.status = RUNNING
            name, scope, content = job.name, job.scope, job.content or b""
            job.content = None

        try:
            result = self._ingest(
                name,
                content,
                scope,
                progress=lambda event: self._set_progress(job_id, event),
                cancel=lambda: self._cancel_requested(job_id),
            )
        except IngestCancelled:
            self._finish(job_id, CANCELLED)
        except Exception as exc:  # the job reports the reason; the worker thread survives
            if not isinstance(exc, ValueError | RuntimeError):
                logger.exception("ingest job %s failed", job_id)
            self._finish(job_id, FAILED, error=str(exc) or type(exc).__name__)
        else:
            self._finish(job_id, DONE, document_id=result.document_id, chunks=result.chunks)

    def _set_progress(self, job_id: str, event: IngestProgress) -> None:
        with self._lock:
            self._jobs[job_id].progress = event

    def _cancel_requested(self, job_id: str) -> bool:
        with self._lock:
            return self._jobs[job_id].cancel_requested

    def _finish(self, job_id: str, status: str, **fields: Any) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job.status = status
            job.content = None
            for key, value in fields.items():
                setattr(job, key, value)

    def _require(self, job_id: str) -> Job:
        job = self._jobs.get(job_id)
        if job is None:
            raise JobNotFound(job_id)
        return job

    def _prune_finished(self) -> None:
        finished = [jid for jid, job in self._jobs.items() if job.status in FINISHED]
        for jid in finished[: max(0, len(finished) - _KEEP_FINISHED)]:
            del self._jobs[jid]


_manager: JobManager | None = None
_manager_lock = threading.Lock()


def get_manager() -> JobManager:
    """The process-wide job manager, created on first use with ``RAG_INGEST_WORKERS`` threads."""
    global _manager
    from src.rag import service  # lazy: the job module itself stays free of the store

    with _manager_lock:
        if _manager is None:
            _manager = JobManager(
                lambda *args, **kwargs: service.ingest_content(*args, **kwargs),
                workers=settings.rag_ingest_workers,
            )
        return _manager
