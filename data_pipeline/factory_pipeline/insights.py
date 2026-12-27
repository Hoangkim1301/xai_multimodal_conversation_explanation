"""Read-only questions about the warehouse, the data behind the MCP tools.

Every query is fixed and parameterised: callers choose values, never SQL. `as_of` hides
everything recorded after that moment, so an answer about a past day stays honest.
"""

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb

from factory_pipeline import config
from factory_pipeline.features import FEATURES

SENSORS = ("volt", "rotate", "pressure", "vibration")


def _rows(sql: str, params: list, warehouse: Path | None = None) -> list[dict[str, Any]]:
    path = str(warehouse or config.WAREHOUSE_PATH)
    with duckdb.connect(path, read_only=True) as con:
        cursor = con.execute(sql, params)
        names = [column[0] for column in cursor.description]
        rows = [dict(zip(names, row)) for row in cursor.fetchall()]
    for row in rows:
        for key, value in row.items():
            if isinstance(value, datetime):
                row[key] = value.isoformat(sep=" ")
    return rows


def _moment(as_of: str | None, warehouse: Path | None) -> datetime:
    """`as_of` as a timestamp; without it, the newest reading in the warehouse."""
    if as_of:
        moment = datetime.fromisoformat(as_of)
        # A bare date means the whole day.
        return moment.replace(hour=23, minute=59) if len(as_of) == 10 else moment
    newest = _rows(
        "select max(event_time) as t from main_marts.fact_telemetry", [], warehouse
    )[0]["t"]
    if newest is None:
        raise ValueError("the warehouse holds no telemetry yet")
    return datetime.fromisoformat(newest)


def _bounded(value: int, low: int, high: int) -> int:
    return max(low, min(high, int(value)))


def list_at_risk_machines(
    as_of: str | None = None, limit: int = 10, warehouse: Path | None = None
) -> dict[str, Any]:
    """Machines ranked by the failure probability of their latest score before `as_of`."""
    moment = _moment(as_of, warehouse)
    machines = _rows(
        """
        with latest as (
            select *, row_number() over (
                partition by machine_id order by feature_time desc, scored_at desc) as rn
            from ml.fact_prediction
            where feature_time <= ? and feature_time > ?
        )
        select l.machine_id, d.model, d.production_line, l.feature_time,
               round(l.failure_probability, 3) as failure_probability, l.prediction
        from latest l
        join main_marts.dim_machine d on d.machine_id = l.machine_id and d.is_current
        where l.rn = 1
        order by l.failure_probability desc, l.machine_id
        limit ?
        """,
        [moment, moment - timedelta(hours=24), _bounded(limit, 1, 50)],
        warehouse,
    )
    return {
        "as_of": moment.isoformat(sep=" "),
        "meaning": "probability of a component failure in the 24 hours after feature_time",
        "machines": machines,
    }


def get_machine_history(
    machine_id: int, days: int = 14, as_of: str | None = None, warehouse: Path | None = None
) -> dict[str, Any]:
    """Errors, maintenance and failures of one machine in the `days` before `as_of`."""
    moment = _moment(as_of, warehouse)
    since = moment - timedelta(days=_bounded(days, 1, 90))
    events = _rows(
        """
        select event_time, 'error' as kind, error_id as detail
          from main_marts.fact_error where machine_id = $1 and event_time between $2 and $3
        union all
        select event_time, 'maintenance', component
          from main_marts.fact_maintenance
         where machine_id = $1 and event_time between $2 and $3
        union all
        select event_time, 'failure', component
          from main_marts.fact_failure where machine_id = $1 and event_time between $2 and $3
        order by 1 desc
        limit 100
        """,
        [int(machine_id), since, moment],
        warehouse,
    )
    return {"machine_id": int(machine_id), "as_of": moment.isoformat(sep=" "), "events": events}


def get_sensor_trend(
    machine_id: int, hours: int = 72, as_of: str | None = None, warehouse: Path | None = None
) -> dict[str, Any]:
    """Sensor averages of one machine in 6 hour blocks before `as_of`."""
    moment = _moment(as_of, warehouse)
    averages = ", ".join(f"round(avg({s}), 1) as {s}" for s in SENSORS)
    blocks = _rows(
        f"""
        select time_bucket(interval '6 hours', event_time) as block_start,
               count(*) as readings, {averages}
        from main_marts.fact_telemetry
        where machine_id = ? and event_time > ? and event_time <= ?
        group by 1 order by 1
        """,
        [int(machine_id), moment - timedelta(hours=_bounded(hours, 6, 336)), moment],
        warehouse,
    )
    return {"machine_id": int(machine_id), "as_of": moment.isoformat(sep=" "), "blocks": blocks}


def get_model_input(
    machine_id: int, as_of: str | None = None, warehouse: Path | None = None
) -> dict[str, Any]:
    """The latest feature row of one machine, ready for the model, and its stored score."""
    moment = _moment(as_of, warehouse)
    rows = _rows(
        f"select feature_time, {', '.join(FEATURES)} from main_marts.ml_features "
        "where machine_id = ? and feature_time <= ? order by feature_time desc limit 1",
        [int(machine_id), moment],
        warehouse,
    )
    if not rows:
        return {"error": f"no feature row for machine {machine_id} up to {moment}"}
    row = rows[0]
    feature_time = row.pop("feature_time")
    try:
        stored = _rows(
            "select prediction, round(failure_probability, 3) as failure_probability, "
            "model_version from ml.fact_prediction where machine_id = ? and feature_time = ? "
            "order by scored_at desc limit 1",
            [int(machine_id), datetime.fromisoformat(feature_time)],
            warehouse,
        )
    except duckdb.CatalogException:  # nothing has been scored yet
        stored = []
    return {
        "machine_id": int(machine_id),
        "feature_time": feature_time,
        # Rounded to keep the row short enough for a model to pass on unchanged.
        "instance": {
            name: round(value, 3) if isinstance(value, float) else value
            for name, value in row.items()
        },
        "stored_prediction": stored[0] if stored else None,
    }
