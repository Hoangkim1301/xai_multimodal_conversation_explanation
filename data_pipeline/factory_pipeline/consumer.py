"""Long running consumer: record each `machine.at_risk` event once in MySQL.

At-least-once delivery is the assumption: a message is acked only after its row is committed, and
the primary key on `event_id` turns a redelivery into a no-op. A bad message goes to the
dead-letter queue. A database that is down is not the message's fault, so it goes back to the
queue. After a lost broker connection the consumer reconnects.

It also writes `alerts.json` next to the export, which the SIMXAI dashboard reads.
"""

import json
import sys
import time
from collections.abc import Callable
from datetime import datetime, timezone

import pymysql

from factory_pipeline import config, db, events

STATUS_FILE = "alerts.json"
STATUS_EVERY_SECONDS = 5
BACKOFF_SECONDS = 5
RECENT = 20

DDL = (
    "create table if not exists maintenance_alert ("
    " event_id varchar(160) primary key, machine_id int not null, alert_date date not null,"
    " first_feature_time datetime not null, readings int not null,"
    " failure_probability double not null, model_version varchar(64) not null,"
    " received_at datetime not null)"
)

COLUMNS = (
    "event_id", "machine_id", "alert_date", "first_feature_time",
    "readings", "failure_probability", "model_version",
)


def store(event: dict) -> bool:
    """Insert the alert once. False means it was already there, so nothing changed."""
    values = [event[name] for name in COLUMNS]
    values[COLUMNS.index("first_feature_time")] = datetime.fromisoformat(
        event["first_feature_time"]
    )
    values.append(datetime.now(timezone.utc).replace(tzinfo=None))
    with db.connect() as connection, connection.cursor() as cursor:
        inserted = cursor.execute(
            f"insert into maintenance_alert ({', '.join(COLUMNS)}, received_at) "
            f"values ({', '.join(['%s'] * len(values))}) "
            "on duplicate key update event_id = event_id",
            values,
        )
        connection.commit()
    return inserted == 1


def process(body: bytes, save: Callable[[dict], bool] = store) -> str:
    """What to do with the message: "ack", "dead" (never valid) or "retry" (try again later)."""
    try:
        event = events.validate(json.loads(body))
    except ValueError as exc:
        print(f"dead-lettered, bad payload: {exc}", file=sys.stderr)
        return "dead"
    try:
        stored = save(event)
    except (pymysql.err.OperationalError, pymysql.err.InterfaceError) as exc:
        print(f"database unavailable, {event['event_id']} goes back: {exc}", file=sys.stderr)
        return "retry"
    except Exception as exc:  # this message cannot be stored; do not let it block the queue
        print(f"dead-lettered {event['event_id']}: {exc}", file=sys.stderr)
        return "dead"
    print(f"{'stored' if stored else 'duplicate'} {event['event_id']}")
    return "ack"


def _recent_alerts() -> tuple[int, list[dict]]:
    with db.connect() as connection, connection.cursor(pymysql.cursors.DictCursor) as cursor:
        cursor.execute("select count(*) as total from maintenance_alert")
        total = cursor.fetchone()["total"]
        cursor.execute(
            f"select {', '.join(COLUMNS)}, received_at from maintenance_alert "
            "order by alert_date desc, failure_probability desc, machine_id limit %s",
            (RECENT,),
        )
        rows = cursor.fetchall()
    for row in rows:
        row["alert_date"] = row["alert_date"].isoformat()
        row["first_feature_time"] = row["first_feature_time"].isoformat(sep=" ")
        row["received_at"] = row["received_at"].replace(tzinfo=timezone.utc).isoformat()
    return total, rows


def write_status(channel) -> None:
    """Queue depths and the newest alerts, for the dashboard. It also is the heartbeat."""
    depth = {
        name: channel.queue_declare(queue, passive=True).method.message_count
        for name, queue in (("waiting", events.QUEUE), ("dead", events.DLQ))
    }
    try:
        total, alerts = _recent_alerts()
    except pymysql.err.Error as exc:  # keep the old file; its age shows that something is wrong
        print(f"status not written: {exc}", file=sys.stderr)
        return
    events.write_status(
        config.EXPORT_DIR / STATUS_FILE,
        {
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "queue": depth,
            "total": total,
            "alerts": alerts,
        },
    )


def _serve(url: str) -> None:
    """One broker connection: consume until it breaks."""
    import pika

    with db.connect() as connection, connection.cursor() as cursor:
        cursor.execute(DDL)
        connection.commit()
    broker = pika.BlockingConnection(pika.URLParameters(url))
    try:
        channel = broker.channel()
        events.declare(channel)
        channel.basic_qos(prefetch_count=1)  # one unacked message at a time
        monitor = broker.channel()
        print("waiting for alerts")
        written = 0.0
        for method, _, body in channel.consume(
            events.QUEUE, auto_ack=False, inactivity_timeout=1
        ):
            if method is not None:
                outcome = process(body)
                if outcome == "ack":
                    channel.basic_ack(method.delivery_tag)
                else:
                    if outcome == "retry":
                        broker.sleep(BACKOFF_SECONDS)  # keeps the heartbeat alive
                    channel.basic_nack(method.delivery_tag, requeue=outcome == "retry")
            if time.monotonic() - written >= STATUS_EVERY_SECONDS:
                write_status(monitor)
                written = time.monotonic()
    finally:
        if broker.is_open:
            broker.close()


def consume(url: str | None = None) -> None:
    """Run until the process is stopped."""
    url = config.RABBITMQ_URL if url is None else url
    if not url:
        raise SystemExit("RABBITMQ_URL is empty; there is no broker to consume from")
    import pika

    while True:
        try:
            _serve(url)
        except (pika.exceptions.AMQPError, pymysql.err.Error, OSError) as exc:
            print(
                f"connection lost ({type(exc).__name__}), retry in {BACKOFF_SECONDS}s",
                file=sys.stderr,
            )
            time.sleep(BACKOFF_SECONDS)


if __name__ == "__main__":
    consume()
