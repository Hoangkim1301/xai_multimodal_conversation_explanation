"""One run per simulated day: arrive, extract, transform and test, score, publish, send
alerts.

Every task can run again for the same day and gives the same result.
"""

from datetime import datetime, timedelta

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG

CLI = "cd /opt/pipeline && venv/bin/python -m factory_pipeline.cli"

with DAG(
    dag_id="factory_daily",
    schedule="@daily",
    start_date=datetime(2015, 12, 1),
    end_date=datetime(2015, 12, 31),
    catchup=False,
    max_active_runs=1,  # DuckDB allows one writer at a time
    default_args={"retries": 2, "retry_delay": timedelta(minutes=1)},
) as dag:
    arrive = BashOperator(
        task_id="simulate_arrivals",
        bash_command=CLI + " replay --until {{ macros.ds_add(ds, 1) }}",
    )
    extract = BashOperator(task_id="extract_to_lake", bash_command=CLI + " extract --from {{ ds }}")
    transform = BashOperator(task_id="dbt_build", bash_command=CLI + " dbt build")
    score = BashOperator(task_id="batch_score", bash_command=CLI + " score --from {{ ds }}")
    publish = BashOperator(
        task_id="publish",
        bash_command=CLI + " export && venv/bin/python -m factory_pipeline.cli dashboard",
    )

    # After publish: a broker that is down turns this task red, but the dashboard is up to date.
    alerts = BashOperator(task_id="publish_alerts", bash_command=CLI + " publish-alerts")

    arrive >> extract >> transform >> score >> publish >> alerts
