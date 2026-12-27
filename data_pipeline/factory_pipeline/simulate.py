"""Replay the historical CSVs into MySQL as if the machines were sending them now.

Every row gets a simulated arrival time (`ingested_at`). A small share arrives late, is sent
twice, or has an impossible sensor value, so the pipeline has real problems to solve. All of
this is deterministic: the same seed gives the same rows on every machine.
"""

import json
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from factory_pipeline import config, db

SEED = 42
LATE_SHARE = 0.01
DUPLICATE_SHARE = 0.005
INVALID_SHARE = 0.0005


def add_arrival(events: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Add `ingested_at`, late arrivals and duplicate rows to an event table."""
    rng = np.random.default_rng(seed)
    out = events.copy()
    delay = pd.to_timedelta(rng.integers(1, 30, len(out)), unit="min")
    late = rng.random(len(out)) < LATE_SHARE
    delay = delay + pd.to_timedelta(np.where(late, rng.integers(24, 49, len(out)), 0), unit="h")
    out["ingested_at"] = out["event_time"] + delay
    copies = out[rng.random(len(out)) < DUPLICATE_SHARE].copy()
    copies["ingested_at"] += timedelta(hours=1)
    return pd.concat([out, copies], ignore_index=True)


def add_invalid(telemetry: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Add extra broken readings (negative rotation). The good reading stays in the table."""
    rng = np.random.default_rng(seed)
    broken = telemetry[rng.random(len(telemetry)) < INVALID_SHARE].copy()
    broken["rotate"] = -1.0
    return pd.concat([telemetry, broken], ignore_index=True)


def _read(name: str) -> pd.DataFrame:
    frame = pd.read_csv(config.SOURCE_DIR / f"PdM_{name}.csv", parse_dates=["datetime"])
    return frame.rename(columns={"datetime": "event_time", "machineID": "machine_id"})


def build_events() -> dict[str, pd.DataFrame]:
    """All event tables with arrival times, in the column layout of the MySQL tables."""
    telemetry = add_invalid(add_arrival(_read("telemetry"), SEED), SEED + 1)
    errors = add_arrival(_read("errors").rename(columns={"errorID": "error_id"}), SEED + 2)
    maintenance = add_arrival(_read("maint").rename(columns={"comp": "component"}), SEED + 3)
    failures = add_arrival(_read("failures").rename(columns={"failure": "component"}), SEED + 4)

    shifts = {0: "night", 1: "early", 2: "late"}
    payloads = [
        json.dumps(
            {
                "machine_id": int(row.machine_id),
                "ts": row.event_time.isoformat(),
                "level": "warn",
                "error": {"code": row.error_id},
                "shift": shifts[(row.event_time.hour + 2) // 8 % 3],
            }
        )
        for row in errors.itertuples()
    ]
    logs = pd.DataFrame({"payload": payloads, "ingested_at": errors["ingested_at"].values})
    return {
        "telemetry": telemetry[
            ["machine_id", "event_time", "volt", "rotate", "pressure", "vibration", "ingested_at"]
        ],
        "errors": errors[["machine_id", "event_time", "error_id", "ingested_at"]],
        "maintenance": maintenance[["machine_id", "event_time", "component", "ingested_at"]],
        "failures": failures[["machine_id", "event_time", "component", "ingested_at"]],
        "machine_logs": logs,
    }


def _load_machines(cursor) -> None:
    machines = pd.read_csv(config.SOURCE_DIR / "PdM_machines.csv")
    rows = [
        (int(m.machineID), m.model, int(m.age), "ABCD"[int(m.machineID) % 4])
        for m in machines.itertuples()
    ]
    # INSERT IGNORE keeps later changes made with `change-machine`.
    cursor.executemany(
        "INSERT IGNORE INTO machines "
        "(machine_id, model, age_years, production_line, updated_at) "
        "VALUES (%s, %s, %s, %s, '2015-01-01 00:00:00')",
        rows,
    )


def replay(until: datetime, batch_size: int = 20_000) -> dict[str, int]:
    """Insert every row that arrived before `until` and was not inserted yet."""
    events = build_events()
    counts: dict[str, int] = {}
    with db.connect() as connection, connection.cursor() as cursor:
        db.create_schema(cursor)
        _load_machines(cursor)
        cursor.execute("SELECT replayed_until FROM replay_state WHERE id = 1")
        found = cursor.fetchone()
        since = found[0] if found else datetime(1900, 1, 1)
        if until <= since:
            print(f"already replayed until {since}, nothing to do")
            return counts
        for table, frame in events.items():
            part = frame[(frame["ingested_at"] >= since) & (frame["ingested_at"] < until)]
            part = part.sort_values("ingested_at")
            columns = ", ".join(part.columns)
            marks = ", ".join(["%s"] * len(part.columns))
            sql = f"INSERT INTO {table} ({columns}) VALUES ({marks})"
            for start in range(0, len(part), batch_size):
                chunk = part.iloc[start : start + batch_size].astype(object)
                cursor.executemany(sql, chunk.values.tolist())
            counts[table] = len(part)
        cursor.execute(
            "INSERT INTO replay_state (id, replayed_until) VALUES (1, %s) "
            "ON DUPLICATE KEY UPDATE replayed_until = VALUES(replayed_until)",
            (until,),
        )
        connection.commit()
    return counts


def change_machine(machine_id: int, production_line: str, at: datetime) -> None:
    """Move a machine to another production line, to create a new SCD2 version."""
    with db.connect() as connection, connection.cursor() as cursor:
        changed = cursor.execute(
            "UPDATE machines SET production_line = %s, updated_at = %s WHERE machine_id = %s",
            (production_line, at, machine_id),
        )
        connection.commit()
    print(f"changed {changed} machine(s)")
