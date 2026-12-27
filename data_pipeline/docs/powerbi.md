# Power BI Desktop (free, Windows)

**Status: guide only. No report has been built yet.**

## 1. Load the data

Choose one source for the warehouse tables:

- **Snowflake:** Get data > Snowflake. Server `<org>-<account>.snowflakecomputing.com`, warehouse
  `FACTORY_WH`, database `FACTORY`, schema `ANALYTICS_MARTS`. Choose **Import**, not DirectQuery:
  the report then still opens after the trial account ends.
- **Parquet:** run `python -m factory_pipeline.cli export`, then Get data > Parquet, once per file
  in `data/export/`.

Tables: `dim_machine`, `dim_date`, `fact_failure`, `fact_error`, `fact_maintenance`,
`agg_machine_daily`. `fact_prediction` is written by the local model and exists only as Parquet.

## 2. Relationships

All are one to many, with a single filter direction.

| From | To |
|---|---|
| `dim_machine[machine_key]` | `machine_key` in `fact_failure`, `fact_error`, `fact_maintenance` |
| `dim_date[date_day]` | `date_day` in the three facts and in `agg_machine_daily` |

Do not relate `dim_machine` by `machine_id`: machine 7 has two versions, so the column is not unique.
`agg_machine_daily` already contains type and line. The line is the one the machine was on **that day**,
so history by line is correct after a machine moves.

## 3. Measures

```dax
Failures = COUNTROWS ( fact_failure )
Errors = COUNTROWS ( fact_error )
Replacements = COUNTROWS ( fact_maintenance )
Machines = DISTINCTCOUNT ( dim_machine[machine_id] )
Failures per machine = DIVIDE ( [Failures], [Machines] )
Avg vibration = AVERAGE ( agg_machine_daily[avg_vibration] )
Complete days = CALCULATE ( COUNTROWS ( agg_machine_daily ), agg_machine_daily[readings] = 24 )
Complete days % = DIVIDE ( [Complete days], COUNTROWS ( agg_machine_daily ) )
```

## 4. Two pages

- **Machine condition:** cards for Failures, Errors and Replacements; columns with Failures by month and
  component; bars with Failures per machine by `production_line`; slicers for line and date.
- **Data quality:** card with Complete days %; columns with Complete days % by month; table of machine
  days with fewer than 24 readings.

## Self-service guide for non-developers

- Start from `agg_machine_daily`: one row per machine and day, nothing to join.
- "Failure" means a component failure event, not an error. Errors do not stop the machine.
- `failure_probability` is a model estimate for the next 24 hours, not a fact.
- Where a number comes from: `python -m factory_pipeline.cli dbt docs generate`, then
  `... dbt docs serve` and open the lineage graph.
