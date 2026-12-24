"""Print the SnowSQL script that uploads the local lake to a stage and loads the raw tables.

An internal stage needs no AWS account. NOT TESTED against a real account.
Usage: python snowflake/make_load_sql.py > data/load.sql
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from factory_pipeline import config  # noqa: E402
from factory_pipeline.extract import SCHEMAS  # noqa: E402


def sql_type(arrow_type) -> str:
    name = str(arrow_type)
    if name.startswith("timestamp"):
        return "timestamp_ntz"
    return {"int64": "number", "int32": "number", "double": "float"}.get(name, "string")


def main() -> None:
    lake = Path(config.LAKE_URI)
    print("use role accountadmin; use warehouse factory_wh; use schema factory.raw;")
    for table, schema in SCHEMAS.items():
        columns = ", ".join(f"{f.name} {sql_type(f.type)}" for f in schema)
        print(f"\ncreate table if not exists {table} ({columns}, load_date date);")
        for file in sorted((lake / "raw" / table).glob("load_date=*/*.parquet")):
            print(f"put 'file://{file.as_posix()}' @lake/{table}/{file.parent.name}/;")
        select = ", ".join(f"$1:{f.name}::{sql_type(f.type)}" for f in schema)
        print(
            f"copy into {table} from (select {select}, "
            "regexp_substr(metadata$filename, 'load_date=([0-9-]+)', 1, 1, 'e')::date "
            f"from @lake/{table}/) file_format = (type = parquet use_logical_type = true);"
        )


if __name__ == "__main__":
    main()
