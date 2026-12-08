"""Per-case runner over the real SSE path (spec section 6).

One case run = one fresh thread; the thread (and its uploaded instance) is
deleted afterwards; cleanup failures are logged, never case failures. The
runner never uploads, replaces or deletes models: it resolves ``catalog_name``
against the live ``/models`` catalog and fails the case early when a model is
missing. Cases run sequentially (``max_concurrency=1``) because the catalog's
active model and the in-memory threads are shared state.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import mimetypes
import re
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from langfuse_eval.api_client import state_messages
from langfuse_eval.prefill import prefill_to_messages, resolve_model_placeholders
from langfuse_eval.transcript import CaseTranscript, build_transcript_from_state

logger = logging.getLogger(__name__)

FAILURE_KINDS = {"infra_timeout", "infra_sdk_error"}


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FailureRecord(StrictModel):
    """One case failure: timeouts and SDK errors are infra failures (retryable,
    excluded from pass rates); budget breaches are agent failures."""

    kind: str
    message: str
    retryable: bool


class CaseRunResult(StrictModel):
    """Everything one case run produced; the experiment task output (Task 5)."""

    transcript: CaseTranscript = Field(default_factory=CaseTranscript)
    per_turn_durations: list[float] = Field(default_factory=list)
    failure: FailureRecord | None = None
    thread_id: str | None = None
    model_aliases: dict[str, str] = Field(default_factory=dict)
    resolved_models: dict[str, str] = Field(default_factory=dict)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


@cache
def _scenario_attachment_paths(root: Path, scenario_id: str) -> tuple[tuple[str, ...], ...] | None:
    """The converted scenario file's attachment paths, per turn.

    Pushed items carry Langfuse media references whose presigned URLs expire;
    the scenario file carries the resolved local fixture paths. Returns ``None``
    when no scenario file matches (e.g. test fixtures or foreign items).
    """
    scenarios_dir = root / "langfuse_eval" / "scenarios"
    if not scenarios_dir.is_dir():
        return None
    import yaml

    for path in sorted(scenarios_dir.glob("*.yaml")):
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            continue
        if not isinstance(data, dict) or data.get("id") != scenario_id:
            continue
        turns = (data.get("input") or {}).get("turns") or []
        return tuple(
            tuple(str(entry) for entry in (turn.get("attachments") or [])) for turn in turns
        )
    return None


@dataclass
class RunnerDeps:
    """Injectable runner collaborators.

    ``api`` is a :class:`~langfuse_eval.api_client.RunnerClient` (or any object
    with the same protocol) built from the FastAPI base URL and the LangGraph
    SDK client; ``build_turn`` is the transcript adapter A; ``refetch_attachment``
    rehydrates an expired media reference from its dataset once.
    """

    api: Any
    build_turn: Callable[..., CaseTranscript] = build_transcript_from_state
    now: Callable[[], float] = time.monotonic
    root: Path = field(default_factory=_repo_root)
    refetch_attachment: Callable[[Any], Awaitable[Any]] | None = None


def _as_mapping(item: Any) -> Mapping[str, Any]:
    if isinstance(item, Mapping):
        return item
    if hasattr(item, "input") and hasattr(item, "id"):
        # Dataset items: read the fields directly. ``model_dump`` converts the
        # LangfuseMediaReference attachments into plain dicts, which lose
        # ``fetch_bytes()`` (verified 2026-11-11 against the live dataset).
        return {
            "id": item.id,
            "input": item.input,
            "expected_output": getattr(item, "expected_output", None),
            "metadata": getattr(item, "metadata", None),
        }
    dump = getattr(item, "model_dump", None)
    if callable(dump):
        return dump(mode="json")
    raise TypeError("item must be a mapping or a pydantic model")


def _looks_like_expiry(exc: BaseException) -> bool:
    """Whether an upload/fetch error looks like an expired media reference."""
    current: BaseException | None = exc
    for _ in range(4):
        if current is None:
            return False
        status = getattr(current, "status_code", None)
        if status in {403, 410}:
            return True
        response = getattr(current, "response", None)
        if getattr(response, "status_code", None) in {403, 410}:
            return True
        if re.search(r"\b(403|410)\b", str(current)):
            return True
        current = current.__cause__ or current.__context__
    return False


def _safe_component(value: str) -> str:
    """Port of the old harness's filename sanitizer."""
    sanitized = re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-.")
    return sanitized or "attachment"


def _media_ref_media_type(attachment: Any) -> str | None:
    direct = getattr(attachment, "content_type", None)
    if isinstance(direct, str) and direct:
        return direct
    props = getattr(attachment, "props", None)
    content_type = getattr(props, "content_type", None)
    if isinstance(content_type, str) and content_type:
        return content_type
    return None


def _attachment_filename(attachment: Any, turn_index: int, index: int) -> str:
    name: str | None = None
    if isinstance(attachment, (str, Path)):
        name = Path(attachment).name
    elif isinstance(attachment, Mapping):
        path = attachment.get("path")
        if isinstance(path, str):
            name = Path(path).name
    if not name:
        name = f"attachment-{turn_index + 1}-{index + 1}"
    return f"simxai-eval-{_safe_component(name)}"


def _ensure_extension(filename: str, media_type: str | None) -> str:
    """The instance route infers the image/text kind from the extension.

    A Langfuse media reference has no file path, so its name has no extension and
    the route answers 422 "Unrecognized file type" (live run 2026-11-11). Derive the
    extension from the media type when the name has none.
    """
    if Path(filename).suffix:
        return filename
    guessed = mimetypes.guess_extension(media_type or "") or ""
    return f"{filename}{guessed}"


async def _fetch_attachment_bytes(
    deps: RunnerDeps,
    attachment: Any,
    turn_index: int,
    index: int,
    local_override: str | None = None,
) -> tuple[str, bytes, str | None]:
    """Fetch one attachment's bytes and derive its upload filename.

    ``local_override`` is the converted scenario's local fixture path; when the
    file exists it wins over any media reference (whose presigned URL may be
    expired). A stale override path falls through to the media handling.
    """
    if local_override:
        path = Path(local_override)
        if not path.is_absolute():
            path = deps.root / path
        if path.is_file():
            media_type = mimetypes.guess_type(path.name)[0]
            return (
                _attachment_filename(path, turn_index, index),
                path.read_bytes(),
                media_type,
            )
    fetch = getattr(attachment, "fetch_bytes", None)
    if callable(fetch):
        # The SDK's LangfuseMediaReference.fetch_bytes() is synchronous; accept an
        # awaitable too so test doubles and future SDK versions both work.
        content = fetch()
        if inspect.isawaitable(content):
            content = await content
        media_type = _media_ref_media_type(attachment)
        return (
            _ensure_extension(_attachment_filename(attachment, turn_index, index), media_type),
            content,
            media_type,
        )
    if isinstance(attachment, (str, Path)):
        path = Path(attachment)
        if not path.is_absolute():
            path = deps.root / path
        media_type = mimetypes.guess_type(path.name)[0]
        return _attachment_filename(attachment, turn_index, index), path.read_bytes(), media_type
    raise TypeError(f"unsupported attachment: {type(attachment).__name__}")


async def _upload_attachment(
    deps: RunnerDeps,
    attachment: Any,
    thread_id: str,
    turn_index: int,
    index: int,
    local_override: str | None = None,
) -> str | None:
    """Upload one attachment; ``None`` on success, else an error message.

    Expiry-shaped fetch failures trigger one dataset refetch and a single retry
    of that upload before the case fails.
    """
    try:
        filename, content, media_type = await _fetch_attachment_bytes(
            deps, attachment, turn_index, index, local_override
        )
        await deps.api.upload_instance(
            filename=filename, content=content, thread_id=thread_id, media_type=media_type
        )
        return None
    except Exception as exc:  # noqa: BLE001 - the failure becomes a case failure record
        if not _looks_like_expiry(exc) or deps.refetch_attachment is None:
            return f"attachment upload failed: {type(exc).__name__}: {exc}"
        try:
            fresh = await deps.refetch_attachment(attachment)
        except Exception as refetch_exc:  # noqa: BLE001
            return f"attachment refetch failed: {type(refetch_exc).__name__}: {refetch_exc}"
        try:
            filename, content, media_type = await _fetch_attachment_bytes(
                deps, fresh, turn_index, index
            )
            await deps.api.upload_instance(
                filename=filename, content=content, thread_id=thread_id, media_type=media_type
            )
            return None
        except Exception as retry_exc:  # noqa: BLE001
            return (
                f"attachment upload failed after refetch: {type(retry_exc).__name__}: {retry_exc}"
            )


async def _consume(stream: Any) -> None:
    async for _ in stream:
        pass


async def _cleanup(deps: RunnerDeps, thread_id: str) -> None:
    """Delete the case's instance and thread; failures logged, never raised."""
    try:
        await deps.api.delete_thread_instance(thread_id)
    except Exception as exc:  # noqa: BLE001 - cleanup must not fail the case
        logger.warning("Langfuse eval cleanup failed for instance of thread %s: %s", thread_id, exc)
    try:
        await deps.api.delete_thread(thread_id)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Langfuse eval cleanup failed for thread %s: %s", thread_id, exc)


def _resolve_models(
    case: Mapping[str, Any], catalog: Sequence[Mapping[str, Any]]
) -> tuple[dict[str, str], dict[str, str], str | None]:
    """Resolve every input model; returns aliases, resolutions and an error."""
    aliases: dict[str, str] = {}
    resolved: dict[str, str] = {}
    for model_ref in (case.get("input") or {}).get("models") or []:
        catalog_name = model_ref.get("catalog_name")
        matches = [model for model in catalog if model.get("name") == catalog_name]
        if not matches:
            return aliases, resolved, f"Required uploaded model is missing: {catalog_name!r}"
        if len(matches) > 1:
            return aliases, resolved, f"Uploaded model name is ambiguous: {catalog_name!r}"
        model_id = matches[0].get("model_id")
        if not isinstance(model_id, str) or not model_id:
            return aliases, resolved, f"Uploaded model has no model_id: {catalog_name!r}"
        aliases[str(model_ref.get("alias", catalog_name))] = model_id
        resolved[str(catalog_name)] = model_id
    return aliases, resolved, None


async def run_case(item: Any, *, deps: RunnerDeps) -> CaseRunResult:
    """Run one dataset item over the real SSE path and return its result."""
    case = _as_mapping(item)
    scenario_id = str(case.get("id", ""))
    suite = str((case.get("metadata") or {}).get("suite", ""))

    catalog = await deps.api.get_models()
    aliases, resolved, model_error = _resolve_models(case, catalog)
    if model_error is not None:
        # Fail before any thread is created; nothing was uploaded.
        return CaseRunResult(
            failure=FailureRecord(kind="infra_sdk_error", message=model_error, retryable=True)
        )

    prefill = [
        resolve_model_placeholders(dict(m), aliases)
        for m in (case.get("input") or {}).get("prefill") or []
    ]
    try:
        thread_id = await deps.api.create_thread(prefill_to_messages(prefill) if prefill else None)
    except Exception as exc:  # noqa: BLE001 - a broken seed is an infra failure, not the model's
        return CaseRunResult(
            failure=FailureRecord(
                kind="infra_sdk_error",
                message=f"prefill seeding failed: {type(exc).__name__}: {exc}",
                retryable=True,
            )
        )
    transcript = CaseTranscript(prefill=prefill)
    durations: list[float] = []
    failure: FailureRecord | None = None
    previous_messages: list[Any] = []
    if prefill:
        # Snapshot after seeding so the live turn's diff never contains the prefill.
        try:
            previous_messages = state_messages(await deps.api.get_state(thread_id))
        except Exception as exc:  # noqa: BLE001
            await _cleanup(deps, thread_id)
            return CaseRunResult(
                failure=FailureRecord(
                    kind="infra_sdk_error",
                    message=f"prefill state capture failed: {type(exc).__name__}: {exc}",
                    retryable=True,
                ),
                thread_id=thread_id,
            )
    # Only the scenario's own models are loaded into the agent's context; the others stay out
    # of the catalog, so the agent never chooses between them and cannot slow down on them.
    case_model_ids = list(dict.fromkeys(aliases.values()))
    budgets = (case.get("metadata") or {}).get("budgets") or {}
    timeout_seconds = float(budgets.get("timeout_seconds", 360.0))
    metadata = {
        "langfuse_session_id": scenario_id,
        "langfuse_tags": ["eval", suite] if suite else ["eval"],
    }

    try:
        for turn_index, turn_spec in enumerate((case.get("input") or {}).get("turns") or []):
            text = str(turn_spec.get("text", ""))
            scenario_paths = _scenario_attachment_paths(deps.root, scenario_id)
            for attachment_index, attachment in enumerate(turn_spec.get("attachments") or []):
                local_override = None
                if scenario_paths is not None and turn_index < len(scenario_paths):
                    turn_paths = scenario_paths[turn_index]
                    if attachment_index < len(turn_paths):
                        local_override = turn_paths[attachment_index]
                error = await _upload_attachment(
                    deps, attachment, thread_id, turn_index, attachment_index, local_override
                )
                if error is not None:
                    failure = FailureRecord(kind="infra_sdk_error", message=error, retryable=True)
                    break
            if failure is not None:
                break

            turn_started = deps.now()
            timed_out = False
            stream_error: str | None = None
            try:
                await asyncio.wait_for(
                    _consume(
                        deps.api.runs_stream(
                            thread_id, text, metadata=metadata, available_model_ids=case_model_ids
                        )
                    ),
                    timeout=timeout_seconds,
                )
            except TimeoutError:
                timed_out = True
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - recorded as an infra failure
                stream_error = f"LangGraph stream failed: {type(exc).__name__}: {exc}"
            duration_ms = (deps.now() - turn_started) * 1000.0

            try:
                state = await deps.api.get_state(thread_id)
            except Exception as exc:  # noqa: BLE001
                message = f"LangGraph state capture failed: {type(exc).__name__}: {exc}"
                if stream_error:
                    message = f"{stream_error}; {message}"
                failure = FailureRecord(kind="infra_sdk_error", message=message, retryable=True)
                break
            messages = state_messages(state)

            turn_transcript = deps.build_turn(
                previous_messages, messages, text, timed_out=timed_out
            )
            for turn in turn_transcript.turns:
                turn.duration_ms = duration_ms
                transcript.turns.append(turn)
            durations.append(duration_ms)
            previous_messages = messages

            if timed_out:
                failure = FailureRecord(
                    kind="infra_timeout",
                    message=f"LangGraph turn exceeded {timeout_seconds} seconds",
                    retryable=True,
                )
                break
            if stream_error is not None:
                failure = FailureRecord(
                    kind="infra_sdk_error", message=stream_error, retryable=True
                )
                break
            # The tool-call budget no longer stops a case (2026-11-25): later turns still run,
            # and the soft ``within_budget`` score records the overrun.
    finally:
        await _cleanup(deps, thread_id)

    return CaseRunResult(
        transcript=transcript,
        per_turn_durations=durations,
        failure=failure,
        thread_id=thread_id,
        model_aliases=aliases,
        resolved_models=resolved,
    )


def run_case_sync(item: Any, *, deps: RunnerDeps) -> Any:
    """Blocking wrapper around :func:`run_case` for CLI use."""
    return asyncio.run(run_case(item, deps=deps))


__all__ = [
    "FAILURE_KINDS",
    "CaseRunResult",
    "FailureRecord",
    "RunnerDeps",
    "run_case",
    "run_case_sync",
]
