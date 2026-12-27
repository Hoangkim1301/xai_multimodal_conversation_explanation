# RabbitMQ: alert hand-off after batch scoring

When batch scoring flags a machine, the pipeline sends an alert to RabbitMQ and a separate
consumer records it. It applies production patterns (outbox, confirms, idempotent consumer,
dead-letter queue) on one machine with one broker node. It is not a production system: no
cluster, no TLS, no monitoring or alerting on the queues.

The volume does not need a broker. The point is the hand-off: a batch job announces its result
instead of others polling a table.

## Flow

```
score ──one transaction──► ml.fact_prediction + ml.alert_outbox        (DuckDB)
publish_alerts ──confirm, mandatory──► exchange factory (topic)
    └─ machine.*.at_risk ─► at_risk_q ─► alert-consumer ─► maintenance_alert   (MySQL)
                               └─ bad message ─► factory.dlx ─► at_risk_dlq
alert-consumer ──► data/export/alerts.json ──► SIMXAI dashboard
publish_alerts ──► data/export/alert_outbox.json ──► SIMXAI dashboard
```

## Decisions

| Decision | Reason |
|---|---|
| Outbox row written in the same transaction as the predictions | a stored prediction cannot lose its alert when the broker is down |
| `publish_alerts` is its own task, after `publish` | a broker outage turns that task red and it retries; the dashboard is still updated |
| Publisher confirms and `mandatory` | a row is marked sent only when a queue has the message |
| One alert per machine and day | many flagged readings of one machine are one thing to do |
| `event_id = machine_id:day:model_version`, primary key in MySQL | at-least-once delivery records each alert once |
| Alerts stored in MySQL, not DuckDB | DuckDB allows one writer; the consumer would collide with `dbt build` |
| Bad message: dead-letter. Database down: back to the queue | only a message that can never succeed leaves the queue |
| Consumer is a service with `restart: unless-stopped`, and reconnects | it listens all the time; it is not a step of the DAG |

## Event

Routing key `machine.<machine_id>.at_risk`:

```json
{
  "event_id": "7:2015-12-01:ab12cd34ef56",
  "event_type": "machine.at_risk",
  "machine_id": 7,
  "alert_date": "2015-12-01",
  "first_feature_time": "2015-12-01T06:00:00",
  "readings": 3,
  "failure_probability": 0.83,
  "model_version": "ab12cd34ef56",
  "scored_at": "2015-12-01T07:00:03"
}
```

A day is announced once. If a later run of the same day flags more readings with the same model,
the alert keeps its first values: an alert someone may have acted on is not rewritten.

## Run

```bash
docker compose --profile airflow up -d --build     # Airflow, MySQL, RabbitMQ, alert-consumer
docker compose exec airflow airflow dags test factory_daily 2015-12-04
docker compose logs alert-consumer
docker compose exec rabbitmq rabbitmqctl list_queues name messages consumers
```

The RabbitMQ UI is on http://localhost:15672.

## Checked on 25 December 2026

| Check | Result |
|---|---|
| Whole DAG for 2015-12-04 | 8 flagged readings became 2 alerts, both stored |
| Same day scored and published again | 0 sent |
| Publish with an unreachable broker | task exits 1, 3 alerts stay waiting with the error recorded |
| Publish again with the broker back | 3 sent, 0 waiting |
| Same message delivered twice | logged as duplicate, total unchanged |
| Message with missing fields | dead-lettered, nothing stored |

Covered by unit tests only, not tried against the running services: the database being down
while the consumer receives (the message goes back to the queue).

## Open

- Nobody acknowledges or closes an alert.
- A dead-lettered message is only counted; inspecting and replaying it is manual.
- A backfill (`score --from ... --to ...`) also queues alerts for past days.
