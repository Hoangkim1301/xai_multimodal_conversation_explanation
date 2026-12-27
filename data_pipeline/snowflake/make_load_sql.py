"""Print the SnowSQL script that uploads the local lake to a stage and loads the raw tables.

An internal stage needs no AWS account. Run on a trial account.
Usage:
    python snowflake/make_load_sql.py > data/load.sql
    python snowflake/make_load_sql.py --from 2015-01-01 --to 2015-03-31 > data/load.sql

`--from`/`--to` filter on the partition's arrival date, so a trial account can be
exercised on a quarter of the lake in seconds instead of uploading ~300
partitions. The dbt models do not filter by date, so a subset simply produces
fewer rows; `ml_features` needs a full 24-hour horizon, which a quarter has.
"""

import argparse
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from factory_pipeline import config  # noqa: E402
from factory_pipeline.extract import SCHEMAS  # noqa: E402


def sql_type(arrow_type) -> str:
    name = str(arrow_type)
    if name.startswith("timestamp"):
        return "timestamp_ntz"
    return {"int64": "number", "int32": "number", "double": "float"}.get(name, "string")


def in_range(path: Path, start: date | None, end: date | None) -> bool:
    """Keep a partition when its `load_date=` folder is inside the requested range."""
    raw = path.parent.name.removeprefix("load_date=")
    try:
        day = date.fromisoformat(raw)
    except ValueError:
        return True  # Unexpected layout: keep it rather than silently dropping data.
    if start is not None and day < start:
        return False
    if end is not None and day > end:
        return False
    return True


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Print the Snowflake load script.")
    parser.add_argument("--from", dest="start", type=date.fromisoformat, default=None,
                        help="first arrival date to load, e.g. 2015-01-01")
    parser.add_argument("--to", dest="end", type=date.fromisoformat, default=None,
                        help="last arrival date to load, e.g. 2015-03-31")
    args = parser.parse_args(argv)

    lake = Path(config.LAKE_URI)
    print("use role accountadmin; use warehouse factory_wh; use schema factory.raw;")
    for table, schema in SCHEMAS.items():
        columns = ", ".join(f"{f.name} {sql_type(f.type)}" for f in schema)
        print(f"\ncreate table if not exists {table} ({columns}, load_date date);")
        files = [
            file
            for file in sorted((lake / "raw" / table).glob("load_date=*/*.parquet"))
            if in_range(file, args.start, args.end)
        ]
        for file in files:
            print(f"put 'file://{file.as_posix()}' @lake/{table}/{file.parent.name}/;")
        if not files:
            print(f"-- no partitions selected for {table}", file=sys.stderr)
            continue
        select = ", ".join(f"$1:{f.name}::{sql_type(f.type)}" for f in schema)
        print(
            f"copy into {table} from (select {select}, "
            "regexp_substr(metadata$filename, 'load_date=([0-9-]+)', 1, 1, 'e')::date "
            f"from @lake/{table}/) file_format = (type = parquet use_logical_type = true);"
        )


if __name__ == "__main__":
    main()
