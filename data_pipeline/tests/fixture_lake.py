"""A small invented lake for tests and CI. No dataset download and no database needed."""

import json
from datetime import datetime, timedelta

import pyarrow as pa

from factory_pipeline import lake
from factory_pipeline.extract import SCHEMAS

START = datetime(2015, 1, 1, 6)


def _write(uri: str, name: str, rows: list[dict], load_date: str) -> None:
    lake.write_partition(pa.Table.from_pylist(rows, schema=SCHEMAS[name]), name, load_date, uri)


def build(uri: str, days: int = 6, load_date: str = "2015-01-10", first_day: int = 0) -> None:
    """Two machines, hourly readings, one duplicate, one broken row and one failure a day."""
    telemetry, errors, maintenance, failures, logs = [], [], [], [], []
    for day in range(first_day, days):
        for hour in range(24):
            at = START + timedelta(days=day, hours=hour)
            for machine in (1, 2):
                row_id = day * 100 + hour * 2 + machine
                telemetry.append(
                    {
                        "id": row_id,
                        "machine_id": machine,
                        "event_time": at,
                        "volt": 170.0 + hour % 5,
                        "rotate": 440.0 - day,
                        "pressure": 100.0,
                        "vibration": 40.0 + machine,
                        "ingested_at": at + timedelta(minutes=5),
                    }
                )
        event = START + timedelta(days=day, hours=12)
        base = {"id": day + 1, "machine_id": 1, "event_time": event, "ingested_at": event}
        errors.append({**base, "error_id": "error1"})
        maintenance.append({**base, "component": "comp1"})
        failures.append({**base, "component": "comp1"})
        payload = {"machine_id": 1, "ts": event.isoformat(), "level": "warn"}
        payload |= {"error": {"code": "error1"}, "shift": "early"}
        logs.append({"id": day + 1, "payload": json.dumps(payload), "ingested_at": event})
    telemetry.append({**telemetry[0], "id": 9001 + first_day})  # sent twice
    telemetry.append({**telemetry[1], "id": 9002 + first_day, "rotate": -1.0})  # broken
    machines = [
        {
            "machine_id": machine,
            "model": f"model{machine}",
            "age_years": 5,
            "production_line": "A",
            "updated_at": datetime(2015, 1, 1),
        }
        for machine in (1, 2)
    ]
    for name, rows in (
        ("telemetry", telemetry),
        ("errors", errors),
        ("maintenance", maintenance),
        ("failures", failures),
        ("machine_logs", logs),
        ("machines", machines),
    ):
        _write(uri, name, rows, load_date)


def machines_with(line: str, updated_at: str, machine: int) -> pa.Table:
    """The machines snapshot after one machine moved to another production line."""
    rows = [
        {
            "machine_id": number,
            "model": f"model{number}",
            "age_years": 5,
            "production_line": line if number == machine else "A",
            "updated_at": datetime.fromisoformat(updated_at)
            if number == machine
            else datetime(2015, 1, 1),
        }
        for number in (1, 2)
    ]
    return pa.Table.from_pylist(rows, schema=SCHEMAS["machines"])
