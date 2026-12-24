"""MCP server (stdio): four read-only tools over the warehouse for any MCP client.

Run: `python -m factory_pipeline.mcp_server` (needs requirements-mcp.txt). Tool descriptions are
what the calling model reads to choose a tool, so they say when to use each one.
"""

from typing import Any, Callable

import duckdb
from fastmcp import FastMCP

from factory_pipeline import insights

server = FastMCP("factory")
READ_ONLY = {"readOnlyHint": True}


def _safe(query: Callable[..., dict], *args: Any) -> dict:
    """Return problems as data, so the calling model can explain them to the user."""
    try:
        return query(*args)
    except (duckdb.Error, ValueError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


@server.tool(annotations=READ_ONLY)
def list_at_risk_machines(as_of: str | None = None, limit: int = 10) -> dict:
    """Which factory machines are likely to fail soon, highest risk first. Use this first when the
    user asks about risk or what to check. `as_of` is a date or timestamp; omit it for the newest
    data."""
    return _safe(insights.list_at_risk_machines, as_of, limit)


@server.tool(annotations=READ_ONLY)
def get_machine_history(machine_id: int, days: int = 14, as_of: str | None = None) -> dict:
    """Recorded errors, maintenance work and failures of one machine in the last `days` days."""
    return _safe(insights.get_machine_history, machine_id, days, as_of)


@server.tool(annotations=READ_ONLY)
def get_sensor_trend(machine_id: int, hours: int = 72, as_of: str | None = None) -> dict:
    """Voltage, rotation, pressure and vibration of one machine, averaged in 6 hour blocks."""
    return _safe(insights.get_sensor_trend, machine_id, hours, as_of)


@server.tool(annotations=READ_ONLY)
def get_model_input(machine_id: int, as_of: str | None = None) -> dict:
    """The model's input row for one machine. To explain why a machine is at risk, or to try a
    what-if, call this and pass `instance` unchanged to the prediction or explanation tool."""
    return _safe(insights.get_model_input, machine_id, as_of)


if __name__ == "__main__":
    server.run(show_banner=False)
