# Snowflake (optional)

**Status: run on a trial account (December 2026): full lake, `dbt build` 27/27 twice.** Everything else in this project runs locally
and for free. The purpose of this target is one thing only: `dbt build` succeeding on a real cloud
warehouse, so the incremental strategy differences are exercised rather than assumed.

## Why this exists

DuckDB and Snowflake do not run the same incremental logic. The models already use `dbt.dateadd`,
`dbt.datediff` and a `delete+insert` strategy; both must be valid on Snowflake too.
That gap — not "learning a tool" — is the whole exercise, and it is what an interview question about
warehouse differences is really asking.

## Run it

A trial account needs no credit card. Do not use a work or university account.

1. **Create the objects.** Run `setup.sql` in a Snowflake worksheet while the role is `ACCOUNTADMIN`,
   then grant `factory_transformer` to your own user:

   ```sql
   grant role factory_transformer to user <YOUR_USER>;
   ```

2. **Install the two things you need.**

   ```bash
   pip install dbt-snowflake snowflake-cli
   ```

3. **Load the lake.** The full lake is ~1 600 partitions and takes several minutes to upload; a quarter
   is enough to build every model, because no model filters by date and `ml_features` only needs a full
   24-hour horizon.

   ```bash
   python snowflake/make_load_sql.py --from 2015-01-01 --to 2015-03-31 > data/load.sql
   snow sql -f data/load.sql
   ```

   `PUT` runs client-side, which is why this needs the Snowflake CLI (or `snowsql`) and cannot be
   pasted into a worksheet. `machines` is a single full snapshot written on the last arrival date: keep
   that date inside the range or the warning `no partitions selected for machines` will appear.

4. **Point dbt at it.** In `.env`:

   ```
   DBT_TARGET=snowflake_trial
   SNOWFLAKE_ACCOUNT=<org>-<account>
   SNOWFLAKE_USER=<your user>
   SNOWFLAKE_PASSWORD=<password>
   ```

   `snowflake_trial` uses password auth on purpose: key-pair auth (the `snowflake` target) needs openssl
   and a fingerprint registered in Snowflake, which is not worth 20 minutes for a trial. Role, warehouse,
   database and schema are overridable through `SNOWFLAKE_ROLE`, `SNOWFLAKE_WAREHOUSE`,
   `SNOWFLAKE_DATABASE`, `SNOWFLAKE_SCHEMA`.

5. **Build and test.**

   ```bash
   python -m factory_pipeline.cli dbt build
   ```

   A successful run means the gap is closed. Nothing else in this project has to move to the cloud:
   model training and scoring keep reading DuckDB.

## Known risks, in the order they will bite

| Risk | Why | What to do |
|---|---|---|
| `PUT` not available | It is a client-side command | Use the Snowflake CLI or `snowsql`, not a worksheet |
| Identifier casing | Snowflake folds unquoted identifiers to upper case, DuckDB keeps lower case | Both sides here are unquoted, so it should hold; if a column is "not found", check the loaded table in `RAW` first |
| `extract(dayofweek ...)` | Numbering follows `WEEK_START`; Snowflake's default is 0 = Sunday, which matches DuckDB | If the account sets `WEEK_START=1`, `dim_date.day_of_week` shifts by one |
| Timestamp precision | The lake writes `timestamp(us)`; `COPY INTO` lands it in `timestamp_ntz` | Check one row after loading, before blaming dbt |
| Incremental strategy | The model asks for `delete+insert`, and dbt-snowflake runs it as a `delete` and an `insert` | Read `target/run/` to confirm |
| Cost | A trial has a credit allowance | Use `XSMALL` and suspend the warehouse when done. This dataset is 880k rows |

`COPY INTO` skips files it already loaded, by name. A rewritten partition with new content has a new
checksum and is loaded again, so staging must deduplicate (it does).

## Evidence from the trial run (December 2026)

Same dbt project, full lake, `dbt build` 27/27 on two runs. Row counts match DuckDB:
`fact_telemetry` 810,565, `ml_features` 269,389, rejected readings 413.

`fact_telemetry` in the marts schema:

![fact_telemetry in Snowflake](../docs/screenshots/snowflake-fact-telemetry.png)

Lineage from `fact_telemetry` to the tables built on it:

![Lineage](../docs/screenshots/snowflake-lineage.png)

Query history, with the `delete` and `insert` of the incremental run:

![Query history](../docs/screenshots/snowflake-query-history.png)
