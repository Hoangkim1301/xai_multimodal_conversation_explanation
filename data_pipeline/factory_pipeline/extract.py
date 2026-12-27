"""Incremental extract: MySQL to the lake, one partition per arrival date.

The partition key is the arrival date, not the event date. A reading that arrives two days
late lands in a new partition, so old partitions never change and a backfill is just a loop.
"""

from datetime import date, datetime, timedelta

import pandas as pd
import pyarrow as pa

from factory_pipeline import db, lake

TIMESTAMP = pa.timestamp("us")
EVENT_BASE = [("id", pa.int64()), ("machine_id", pa.int32()), ("event_time", TIMESTAMP)]
SCHEMAS = {
    "telemetry": pa.schema(
        EVENT_BASE
        + [(name, pa.float64()) for name in ("volt", "rotate", "pressure", "vibration")]
        + [("ingested_at", TIMESTAMP)]
    ),
    "errors": pa.schema(EVENT_BASE + [("error_id", pa.string()), ("ingested_at", TIMESTAMP)]),
    "maintenance": pa.schema(
        EVENT_BASE + [("component", pa.string()), ("ingested_at", TIMESTAMP)]
    ),
    "failures": pa.schema(EVENT_BASE + [("component", pa.string()), ("ingested_at", TIMESTAMP)]),
    "machine_logs": pa.schema(
        [("id", pa.int64()), ("payload", pa.string()), ("ingested_at", TIMESTAMP)]
    ),
    "machines": pa.schema(
        [
            ("machine_id", pa.int32()),
            ("model", pa.string()),
            ("age_years", pa.int32()),
            ("production_line", pa.string()),
            ("updated_at", TIMESTAMP),
        ]
    ),
}


def _query(cursor, table: str, start: datetime, end: datetime) -> pd.DataFrame:
    names = SCHEMAS[table].names
    sql = f"SELECT {', '.join(names)} FROM {table}"
    if table == "machines":
        cursor.execute(sql)
    else:
        cursor.execute(
            f"{sql} WHERE ingested_at >= %s AND ingested_at < %s ORDER BY id", (start, end)
        )
    return pd.DataFrame(cursor.fetchall(), columns=names)


def extract(first: date, last: date | None = None) -> dict[str, int]:
    """Write the partitions for arrival dates `first` to `last`, both included."""
    last = last or first
    start = datetime.combine(first, datetime.min.time())
    end = datetime.combine(last, datetime.min.time()) + timedelta(days=1)
    days = [first + timedelta(days=n) for n in range((last - first).days + 1)]
    counts: dict[str, int] = {}
    with db.connect() as connection, connection.cursor() as cursor:
        for table, schema in SCHEMAS.items():
            frame = _query(cursor, table, start, end)
            counts[table] = len(frame)
            if table == "machines":
                part = pa.Table.from_pandas(frame, schema=schema, preserve_index=False)
                lake.write_partition(part, table, last.isoformat())
                continue
            by_day = dict(tuple(frame.groupby(frame["ingested_at"].dt.date))) if len(frame) else {}
            for day in days:
                chunk = by_day.get(day, frame.iloc[0:0])
                part = pa.Table.from_pandas(chunk, schema=schema, preserve_index=False)
                lake.write_partition(part, table, day.isoformat())
    return counts
