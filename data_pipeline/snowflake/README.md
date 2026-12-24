# Snowflake (optional)

**Status: written, not tested.** Everything else in this project runs locally and for free.
Snowflake has a time limited free trial; check the current terms before you sign up.

1. Run `setup.sql` in a worksheet as `ACCOUNTADMIN`, then grant `factory_transformer` to your user.
2. `python snowflake/make_load_sql.py > data/load.sql`, then `snowsql -f data/load.sql`.
3. `pip install dbt-snowflake`, set `SNOWFLAKE_ACCOUNT`, `SNOWFLAKE_USER`,
   `SNOWFLAKE_PRIVATE_KEY_PATH` and `DBT_TARGET=snowflake`, then `python -m factory_pipeline.cli dbt build`.

Things to check first: column name casing, `extract(dayofweek ...)` numbering, timestamp
precision after `COPY INTO`. Model training and scoring still read DuckDB.

`COPY INTO` skips files it already loaded, by name. A rewritten partition with new content has a
new checksum and is loaded again, so staging must deduplicate (it does).
