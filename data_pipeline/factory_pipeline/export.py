"""Export the marts to Parquet for Power BI Desktop or any other BI tool."""

import duckdb

from factory_pipeline import config

TABLES = (
    "main_marts.dim_machine",
    "main_marts.dim_date",
    "main_marts.agg_machine_daily",
    "main_marts.fact_failure",
    "main_marts.fact_maintenance",
    "main_marts.fact_error",
    "ml.fact_prediction",
)


def export() -> None:
    config.EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(config.WAREHOUSE_PATH), read_only=True) as con:
        for table in TABLES:
            target = (config.EXPORT_DIR / f"{table.split('.')[1]}.parquet").as_posix()
            con.execute(f"copy (select * from {table}) to '{target}' (format parquet)")
    print(f"exported {len(TABLES)} tables to {config.EXPORT_DIR}")
