# Power BI Desktop (free, Windows)

Power BI has no built-in DuckDB connector, so it reads the Parquet export.

1. `python -m factory_pipeline.cli export` writes the tables to `data/export/`.
2. Get data > Parquet, once per file.
3. Model view: relate `dim_machine[machine_id]` (filter `is_current`) to `agg_machine_daily`,
   `fact_failure` and `fact_prediction`; relate `dim_date[date_day]` to the daily tables.
4. Page "Today": table of machines with the highest `failure_probability`.
5. Page "History": failures per month by component, error count and vibration per machine.

Publishing to the Power BI service needs a licence. Not needed here: show Desktop, or open
`data/export/dashboard.html`, which needs no tool at all.

## Self-service guide for non-developers

- Start from `agg_machine_daily`: one row per machine and day, nothing to join.
- "Failure" means a component failure event, not an error. Errors do not stop the machine.
- `failure_probability` is a model estimate for the next 24 hours, not a fact.
- Where a number comes from: `python -m factory_pipeline.cli dbt docs generate`, then
  `... dbt docs serve` and open the lineage graph.
