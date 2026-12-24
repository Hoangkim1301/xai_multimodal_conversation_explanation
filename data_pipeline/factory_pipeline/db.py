"""MySQL connection and schema."""

from contextlib import contextmanager
from typing import Iterator

import pymysql

from factory_pipeline import config


@contextmanager
def connect() -> Iterator[pymysql.connections.Connection]:
    """Open a connection to the source database and close it afterwards."""
    connection = pymysql.connect(**config.MYSQL, autocommit=False)
    try:
        yield connection
    finally:
        connection.close()


def create_schema(cursor) -> None:
    """Create the source tables if they do not exist."""
    text = (config.ROOT / "sql" / "mysql" / "schema.sql").read_text(encoding="utf-8")
    lines = [line.split("--")[0] for line in text.splitlines()]
    for statement in "\n".join(lines).split(";"):
        if statement.strip():
            cursor.execute(statement)
