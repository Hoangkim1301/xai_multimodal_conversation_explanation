"""Event contract, outbox and consumer decisions. No broker or MySQL needed."""

import json
from datetime import datetime

import duckdb
import pandas as pd
import pymysql
import pytest

from factory_pipeline import config, consumer, events, outbox


def sample(machine_id=7, model_version="ab12cd34ef56", **overrides):
    """A valid event; `overrides` replace fields of the finished payload."""
    event = events.build_event(
        machine_id=machine_id,
        first_feature_time=datetime(2015, 12, 1, 6, 0),
        readings=3,
        failure_probability=0.83,
        model_version=model_version,
        scored_at=datetime(2015, 12, 1, 7, 0, 3),
    )
    event.update(overrides)
    return event


def predictions(*rows):
    """Rows of (machine_id, day, hour, prediction, probability)."""
    return pd.DataFrame(
        [
            {
                "machine_id": machine,
                "feature_time": pd.Timestamp(2015, 12, day, hour),
                "model_version": "v1",
                "prediction": prediction,
                "failure_probability": probability,
                "scored_at": pd.Timestamp(2015, 12, day, 23),
            }
            for machine, day, hour, prediction, probability in rows
        ]
    )


@pytest.fixture()
def warehouse(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WAREHOUSE_PATH", tmp_path / "warehouse.duckdb")
    monkeypatch.setattr(config, "EXPORT_DIR", tmp_path / "export")
    frame = predictions(
        (7, 1, 0, "failure", 0.6),
        (7, 1, 3, "failure", 0.9),
        (7, 2, 0, "failure", 0.7),
        (8, 1, 0, "failure", 0.8),
        (9, 1, 0, "no_failure", 0.1),
    )
    with duckdb.connect(str(config.WAREHOUSE_PATH)) as con:
        con.execute("create schema ml")
        assert outbox.enqueue(con, frame) == 3
        assert outbox.enqueue(con, frame) == 0  # scoring the day again adds nothing
    return tmp_path


def status(tmp_path):
    return json.loads((tmp_path / "export" / outbox.STATUS_FILE).read_text(encoding="utf-8"))


def test_payload_has_every_documented_field():
    event = sample()
    assert list(event) == list(events.REQUIRED)
    assert event["event_id"] == "7:2015-12-01:ab12cd34ef56"
    assert events.validate(json.loads(json.dumps(event))) == event
    assert events.routing_key(7) == "machine.7.at_risk"


@pytest.mark.parametrize(
    "change",
    [{"failure_probability": 1.4}, {"machine_id": "7"}, {"readings": 0}, {"alert_date": "soon"}],
)
def test_implausible_payloads_are_refused(change):
    with pytest.raises(ValueError):
        events.validate({**sample(), **change})


def test_one_alert_per_machine_and_day_with_its_highest_probability(warehouse):
    with duckdb.connect(str(config.WAREHOUSE_PATH)) as con:
        rows = con.execute("select payload from ml.alert_outbox order by event_id").fetchall()
    first = json.loads(rows[0][0])
    assert [json.loads(r[0])["event_id"] for r in rows] == [
        "7:2015-12-01:v1", "7:2015-12-02:v1", "8:2015-12-01:v1",
    ]
    assert (first["readings"], first["failure_probability"]) == (2, 0.9)


def test_without_a_broker_the_alerts_stay_waiting(warehouse):
    assert outbox.publish_pending(url="") == 0
    assert status(warehouse)["pending"] == 3


def test_a_broker_failure_keeps_what_was_not_confirmed(warehouse, monkeypatch):
    def fails_after_one(batch, url, on_sent):
        on_sent(batch[0]["event_id"])
        raise ConnectionError("broker gone")

    monkeypatch.setattr(events, "publish", fails_after_one)
    with pytest.raises(ConnectionError):
        outbox.publish_pending(url="amqp://broker")
    assert (status(warehouse)["sent"], status(warehouse)["pending"]) == (1, 2)
    assert "broker gone" in status(warehouse)["last_error"]

    seen = []

    def works(batch, url, on_sent):
        for event in batch:
            seen.append(event["event_id"])
            on_sent(event["event_id"])

    monkeypatch.setattr(events, "publish", works)
    assert outbox.publish_pending(url="amqp://broker") == 2
    assert seen == ["7:2015-12-02:v1", "8:2015-12-01:v1"]
    assert (status(warehouse)["pending"], status(warehouse)["last_error"]) == (0, None)


def test_consumer_decides_between_ack_dead_letter_and_retry():
    body = json.dumps(sample()).encode()

    def raising(error):
        def save(event):
            raise error

        return save

    assert consumer.process(body, lambda event: True) == "ack"
    assert consumer.process(body, lambda event: False) == "ack"  # a redelivery
    assert consumer.process(b"not json", lambda event: True) == "dead"
    assert consumer.process(json.dumps({"event_id": "x"}).encode()) == "dead"
    assert consumer.process(body, raising(pymysql.err.OperationalError(2003, "down"))) == "retry"
    assert consumer.process(body, raising(pymysql.err.DataError(1406, "too long"))) == "dead"
