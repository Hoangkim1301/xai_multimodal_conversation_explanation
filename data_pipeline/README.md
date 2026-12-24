# Data Engineering use case: predictive maintenance for a simulated factory

An ELT pipeline that brings machine data from an operational database to a tested warehouse,
scores every machine for failure risk each day, and hands the model to the SIMXAI agent so an
engineer can ask **why** a machine is flagged.

```mermaid
flowchart LR
    S[Machine simulator] --> M[(MySQL, OLTP)]
    M -->|incremental extract| L[(Parquet lake<br/>folder, MinIO or S3)]
    L --> D[dbt on DuckDB<br/>staging and star schema]
    D --> F[ml_features]
    F --> R[Batch scoring]
    R --> P[(fact_prediction)]
    D --> B[Dashboard / Power BI]
    P --> B
    F -. train .-> K[model.pkl]
    K --> R
    K --> A[SIMXAI agent:<br/>why is this machine flagged?]
    O[Airflow] -. daily .-> M
```

Everything runs on one machine with free tools.

## Run it

Needs Docker and Python 3.12. Commands run in `data_pipeline/`.

```bash
python -m venv .venv && . .venv/Scripts/activate   # Linux/macOS: . .venv/bin/activate
pip install -r requirements.txt
docker compose up -d --wait mysql
python -m factory_pipeline.cli all        # download, load, dbt, train, score, dashboard
```

`all` loads history up to 30 November 2015 and leaves December for daily runs:

```bash
python -m factory_pipeline.cli run-day --date 2015-12-01
```

Airflow (UI on http://localhost:18780):

```bash
docker compose --profile airflow up -d --build airflow
docker compose exec airflow cat /opt/airflow/simple_auth_manager_passwords.json.generated
docker compose exec airflow airflow dags test factory_daily 2015-12-02
```

MinIO instead of a local folder: `docker compose --profile s3 up -d minio`, copy
`.env.example` to `.env`, set `LAKE_URI=s3://factory-lake`, then `extract` and `dbt build`.

Tests (no database or download needed): `python -m pytest tests`.

## Design decisions

| Decision | Reason |
|---|---|
| ELT: raw files first, transform in the warehouse | logic can be fixed and rerun |
| Lake partitioned by **arrival** date | late data never rewrites old partitions; backfill is a loop |
| Deduplicate in staging, keep rejected rows visible | devices resend data; nothing disappears silently |
| Incremental fact with a 2 day lookback | late arrivals and reruns are safe |
| SCD2 snapshot for machines | a machine that moves keeps its history |
| Features look back only, the label looks forward only | no leakage, checked by a test |
| Time based train/test split | a random split would mix past and future |
| Upsert predictions by machine, time, model version | reruns do not duplicate |

## Model

Random forest, tested on October and November 2015: precision and recall for failures are
both about 0.99, against 0.98 accuracy for always saying "no failure". **These scores are so
high because the data is simulated** and errors and sensor shifts announce failures very
regularly. Real machine data will not behave like this.

Open in the agent: upload `data/model/factory_failure_model.pkl` with `metadata.json`, then
`training.csv`. `example_instances.json` has machines to ask about.

## Limits

- Data: [Microsoft Azure Predictive Maintenance](https://www.kaggle.com/datasets/arnabbiswas1/microsoft-azure-predictive-maintenance),
  simulated, licence listed as unknown, so it is downloaded and never committed.
- Arrival times, late rows, duplicates, broken rows, production lines and JSON logs are simulated.
- About 880,000 rows: this is not big data.
- Features at a point in time use readings that may have arrived later (about 1% arrive late).
- The Snowflake target is written but not tested, see `snowflake/`.

## Ask the warehouse from an AI agent (MCP)

`factory_pipeline/mcp_server.py` offers four read-only tools: `list_at_risk_machines`,
`get_machine_history`, `get_sensor_trend` and `get_model_input`. The queries are fixed, so an
agent chooses values and never writes SQL.

```bash
pip install -r requirements-mcp.txt
```

Point any MCP client at it. For SIMXAI, set `MCP_ENABLED=true` and `MCP_CONFIG` to the absolute
path of a file like this (with the Slack gateway off), then upload the factory model:

```json
{"mcpServers": {"factory": {
  "command": "<absolute path>/data_pipeline/.venv/Scripts/python.exe",
  "args": ["-m", "factory_pipeline.mcp_server"],
  "env": {"PYTHONPATH": "<absolute path>/data_pipeline"}
}}}
```

Ask: "Which machines are at risk today?" and then "Why is the first one flagged?"

Limits: tool results are sent to the LLM server; the agent copies the model input row from one
tool to the next, so check it in the tool trace; its wording of an explanation can overstate what
the numbers show.
