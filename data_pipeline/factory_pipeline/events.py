"""The `machine.at_risk` event: its contract, the RabbitMQ topology and a confirmed publish.

One event is one machine on one day, however many of its readings were flagged that day.
See `docs/rabbitmq-plan.md`.
"""

import json
import os
from collections.abc import Callable, Iterable
from datetime import date, datetime
from pathlib import Path

EXCHANGE = "factory"
DLX = "factory.dlx"
QUEUE = "at_risk_q"
DLQ = "at_risk_dlq"
DEAD_KEY = "dead"
BINDING = "machine.*.at_risk"
EVENT_TYPE = "machine.at_risk"

# field name -> accepted types, in the order the payload documents them
REQUIRED = {
    "event_id": str,
    "event_type": str,
    "machine_id": int,
    "alert_date": str,
    "first_feature_time": str,
    "readings": int,
    "failure_probability": (int, float),
    "model_version": str,
    "scored_at": str,
}


class InvalidEvent(ValueError):
    """A payload that must not reach the alert table."""


def routing_key(machine_id: int) -> str:
    return f"machine.{int(machine_id)}.at_risk"


def event_id(machine_id: int, alert_date: date, model_version: str) -> str:
    """Scoring the same day again with the same model gives the same id."""
    return f"{int(machine_id)}:{alert_date.isoformat()}:{model_version}"


def build_event(
    machine_id,
    first_feature_time: datetime,
    readings,
    failure_probability,
    model_version: str,
    scored_at: datetime,
) -> dict:
    day = first_feature_time.date()
    return {
        "event_id": event_id(machine_id, day, model_version),
        "event_type": EVENT_TYPE,
        "machine_id": int(machine_id),
        "alert_date": day.isoformat(),
        "first_feature_time": first_feature_time.isoformat(),
        "readings": int(readings),
        "failure_probability": float(failure_probability),
        "model_version": str(model_version),
        "scored_at": scored_at.isoformat(),
    }


def validate(payload: dict) -> dict:
    """Raise `InvalidEvent` unless the payload is complete, typed and plausible."""
    if not isinstance(payload, dict):
        raise InvalidEvent(f"payload is {type(payload).__name__}, not an object")
    missing = [name for name in REQUIRED if name not in payload]
    if missing:
        raise InvalidEvent(f"missing fields: {', '.join(missing)}")
    for name, kinds in REQUIRED.items():
        value = payload[name]
        if isinstance(value, bool) or not isinstance(value, kinds):
            raise InvalidEvent(f"{name} has an unexpected type: {type(value).__name__}")
    if payload["event_type"] != EVENT_TYPE:
        raise InvalidEvent(f"unknown event_type: {payload['event_type']}")
    if not 0.0 <= payload["failure_probability"] <= 1.0:
        raise InvalidEvent(f"failure_probability out of range: {payload['failure_probability']}")
    if payload["readings"] < 1:
        raise InvalidEvent("readings must be at least 1")
    date.fromisoformat(payload["alert_date"])
    datetime.fromisoformat(payload["first_feature_time"])
    return payload


def declare(channel) -> None:
    """Create the topology. Idempotent, so producer and consumer can both call it."""
    channel.exchange_declare(EXCHANGE, exchange_type="topic", durable=True)
    channel.exchange_declare(DLX, exchange_type="direct", durable=True)
    channel.queue_declare(
        QUEUE,
        durable=True,
        arguments={
            "x-dead-letter-exchange": DLX,
            "x-dead-letter-routing-key": DEAD_KEY,
        },
    )
    channel.queue_bind(QUEUE, EXCHANGE, routing_key=BINDING)
    channel.queue_declare(DLQ, durable=True)  # no consumer: inspect and replay by hand
    channel.queue_bind(DLQ, DLX, routing_key=DEAD_KEY)


def publish(events: Iterable[dict], url: str, on_sent: Callable[[str], None]) -> None:
    """Send persistent messages. `on_sent(event_id)` runs only after the broker confirmed one.

    `mandatory` with confirms makes a message that no queue would receive an error, not a loss.
    """
    import pika  # pinned to 1.5.x: BlockingConnection, which 2.0 removes

    connection = pika.BlockingConnection(pika.URLParameters(url))
    try:
        channel = connection.channel()
        declare(channel)
        channel.confirm_delivery()
        for event in events:
            channel.basic_publish(
                exchange=EXCHANGE,
                routing_key=routing_key(event["machine_id"]),
                body=json.dumps(validate(event)),
                properties=pika.BasicProperties(
                    content_type="application/json",
                    delivery_mode=2,
                    message_id=event["event_id"],
                ),
                mandatory=True,
            )
            on_sent(event["event_id"])
    finally:
        connection.close()


def write_status(path: Path, body: dict) -> None:
    """Replace a status file in one step, so a reader never sees half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_suffix(f".{os.getpid()}.tmp")
    draft.write_text(json.dumps(body, indent=2), encoding="utf-8")
    draft.replace(path)
