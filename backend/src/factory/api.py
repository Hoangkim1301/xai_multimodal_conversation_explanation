"""Read-only factory dashboard routes (``/factory/...``), mounted only with FACTORY_ENABLED."""

from collections.abc import Callable
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query

from src.factory import data

router = APIRouter(prefix="/factory", tags=["factory"])


@router.get("/status")
def status() -> dict[str, bool]:
    """Tells the web UI that the plugin is on. It does not say whether data exists."""
    return {"enabled": True}


Line = Annotated[str | None, Query(max_length=8)]
# 0 means the whole history.
Days = Annotated[int, Query(ge=0, le=3650)]


def _load(read: Callable[[], Any]) -> Any:
    try:
        return read()
    except data.DataUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


# Plain `def`: FastAPI runs these in a worker thread, so reading files does not block the loop.
@router.get("/overview")
def overview(line: Line = None, days: Days = data.DEFAULT_DAYS) -> dict[str, Any]:
    return _load(lambda: data.overview(line, days))


@router.get("/maintenance")
def maintenance(line: Line = None, days: Days = data.DEFAULT_DAYS) -> dict[str, Any]:
    return _load(lambda: data.maintenance(line, days))


@router.get("/pipeline")
def pipeline() -> dict[str, Any]:
    return _load(data.pipeline_report)


@router.get("/alerts")
def alerts() -> dict[str, Any]:
    return _load(data.alerts)


@router.get("/machines/{machine_id}/history")
def history(machine_id: int, days: Days = data.DEFAULT_DAYS) -> dict[str, Any]:
    rows = _load(lambda: data.machine_history(machine_id, days))
    if rows is None:
        raise HTTPException(status_code=404, detail="Unknown machine.")
    return {"machine_id": machine_id, "days": rows}
