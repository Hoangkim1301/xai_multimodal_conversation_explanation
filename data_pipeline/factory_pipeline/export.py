"""Export the marts to Parquet for Power BI Desktop or any other BI tool."""

import duckdb

from factory_pipeline import config
from factory_pipeline.features import FEATURES
from factory_pipeline.report import build_report

TABLES = (
    "main_marts.dim_machine",
    "main_marts.dim_date",
    "main_marts.agg_machine_daily",
    "main_marts.fact_failure",
    "main_marts.fact_maintenance",
    "main_marts.fact_error",
    "ml.fact_prediction",
)


# Latest scored feature row per machine: what the SIMXAI dashboard shows and asks about.
MACHINE_INPUT = f"""
    select p.machine_id, p.feature_time, p.prediction, p.failure_probability, p.model_version,
           {', '.join(f'f.{name}' for name in FEATURES)}
    from ml.fact_prediction p
    join main_marts.ml_features f using (machine_id, feature_time)
    qualify row_number() over (
        partition by p.machine_id order by p.feature_time desc, p.scored_at desc) = 1
"""


def export() -> None:
    config.EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(config.WAREHOUSE_PATH), read_only=True) as con:
        for table in TABLES:
            target = (config.EXPORT_DIR / f"{table.split('.')[1]}.parquet").as_posix()
            con.execute(f"copy (select * from {table}) to '{target}' (format parquet)")
        target = (config.EXPORT_DIR / "machine_input.parquet").as_posix()
        con.execute(f"copy ({MACHINE_INPUT}) to '{target}' (format parquet)")
    build_report()
    print(f"exported {len(TABLES) + 1} tables and the report to {config.EXPORT_DIR}")
