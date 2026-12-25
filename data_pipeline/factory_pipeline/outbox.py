"""Transactional outbox: alerts waiting to be sent, stored with the predictions.

`score` adds rows in the same transaction as its predictions, so a flagged machine cannot be
stored without its alert. `publish_pending` sends what is still unsent. A broker that is down
loses nothing: the rows stay until a later run sends them.
"""

import json
from datetime import datetime, timezone

import duckdb
import pandas as pd

from factory_pipeline import config, events

STATUS_FILE = "alert_outbox.json"

DDL = (
    "create table if not exists ml.alert_outbox ("
    " event_id varchar primary key, payload varchar, created_at timestamp,"
    " published_at timestamp, attempts integer default 0, last_error varchar)"
)


def enqueue(con: duckdb.DuckDBPyConnection, predictions: pd.DataFrame) -> int:
    """One alert per flagged machine and day. A day that already has one is left as it is."""
    con.execute(DDL)
    flagged = predictions[predictions["prediction"] == "failure"]
    if flagged.empty:
        return 0
    added = 0
    groups = flagged.groupby(
        ["machine_id", flagged["feature_time"].dt.date, "model_version"], sort=True
    )
    for (machine_id, _, version), rows in groups:
        event = events.validate(
            events.build_event(
                machine_id=machine_id,
                first_feature_time=rows["feature_time"].min().to_pydatetime(),
                readings=len(rows),
                failure_probability=rows["failure_probability"].max(),
                model_version=version,
                scored_at=rows["scored_at"].max().to_pydatetime(),
            )
        )
        inserted = con.execute(
            "insert into ml.alert_outbox (event_id, payload, created_at) values (?, ?, ?)"
            " on conflict (event_id) do nothing returning event_id",
            [event["event_id"], json.dumps(event), datetime.now()],
        ).fetchone()
        added += inserted is not None
    return added


def _connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(str(config.WAREHOUSE_PATH))
    con.execute("create schema if not exists ml")
    con.execute(DDL)
    return con


def _record(sent: list[str], error: str | None) -> dict:
    """Mark what was sent, note the error on the rest, and write the status file."""
    now = datetime.now()
    with _connect() as con:
        for event_id in sent:
            con.execute(
                "update ml.alert_outbox set published_at = ?, attempts = attempts + 1,"
                " last_error = null where event_id = ?",
                [now, event_id],
            )
        if error:
            con.execute(
                "update ml.alert_outbox set attempts = attempts + 1, last_error = ?"
                " where published_at is null",
                [error],
            )
        pending, total = con.execute(
            "select count(*) filter (where published_at is null), count(*) from ml.alert_outbox"
        ).fetchone()
    status = {
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pending": pending,
        "sent": total - pending,
        "last_error": error,
    }
    events.write_status(config.EXPORT_DIR / STATUS_FILE, status)
    return status


def publish_pending(url: str | None = None) -> int:
    """Send every unsent alert. Raises when the broker fails, so the task fails and retries.

    The warehouse is closed while sending: DuckDB allows a single writer.
    """
    url = config.RABBITMQ_URL if url is None else url
    with _connect() as con:
        waiting = [
            json.loads(row[0])
            for row in con.execute(
                "select payload from ml.alert_outbox where published_at is null order by event_id"
            ).fetchall()
        ]
    sent: list[str] = []
    error = None
    try:
        if url and waiting:
            events.publish(waiting, url, sent.append)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}".rstrip(": ")[:300]
        raise
    finally:
        status = _record(sent, error)
        print(f"alerts: {len(sent)} sent, {status['pending']} waiting")
        if waiting and not url:
            print("RABBITMQ_URL is empty: the alerts stay in the outbox")
    return len(sent)
