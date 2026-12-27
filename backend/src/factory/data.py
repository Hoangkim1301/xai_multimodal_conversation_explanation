"""Read the Parquet files that `data_pipeline` exports. No pipeline code is imported.

The files are the whole contract between the two: see `data_pipeline/factory_pipeline/export.py`.
Reading the export, not the DuckDB warehouse, avoids a file lock while the pipeline writes.
"""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.config.settings import settings

# Columns of machine_input that describe the score; all other columns are model inputs.
SCORE_COLUMNS = ("machine_id", "feature_time", "prediction", "failure_probability", "model_version")
DEFAULT_DAYS = 90
# The alert consumer rewrites its status file every few seconds; older than this means stopped.
CONSUMER_STALE_AFTER = timedelta(seconds=60)
# Age groups for the maintenance page: (upper bound in years, label).
AGE_GROUPS = ((5, "0-5"), (10, "6-10"), (15, "11-15"), (200, "16+"))


class DataUnavailable(Exception):
    """The export is missing or cannot be read. The message is safe to show to the user."""


def export_dir() -> Path:
    configured = settings.factory_data_dir.strip()
    if configured:
        return Path(configured)
    return Path(__file__).resolve().parents[3] / "data_pipeline" / "data" / "export"


def _read(table: str) -> pd.DataFrame:
    try:
        return pd.read_parquet(export_dir() / f"{table}.parquet")
    except FileNotFoundError as exc:
        raise DataUnavailable(
            f"{table}.parquet was not found. Run `python -m factory_pipeline.cli export` "
            "in data_pipeline/, or set FACTORY_DATA_DIR."
        ) from exc
    except ImportError as exc:
        hint = 'Install the factory extra: pip install "./backend[factory]".'
        raise DataUnavailable(hint) from exc
    except (OSError, ValueError) as exc:
        raise DataUnavailable(f"{table}.parquet could not be read. Export it again.") from exc


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """JSON-safe rows: numpy scalars become Python values, missing values become None."""
    return [
        {
            name: None if pd.isna(value) else getattr(value, "item", lambda v=value: v)()
            for name, value in row.items()
        }
        for row in frame.to_dict("records")
    ]


def _machines() -> pd.DataFrame:
    """One row per machine with its latest score, highest risk first."""
    scores = _read("machine_input")
    lines = _read("dim_machine")
    lines = lines.loc[lines["is_current"], ["machine_id", "production_line"]]
    joined = scores.merge(lines, on="machine_id", how="left")
    return joined.sort_values(["failure_probability", "machine_id"], ascending=[False, True])


def _machine_entry(row: dict[str, Any]) -> dict[str, Any]:
    inputs = {
        name: round(value, 3) if isinstance(value, float) else value
        for name, value in row.items()
        if name not in SCORE_COLUMNS and name != "production_line"
    }
    return {
        "machine_id": row["machine_id"],
        "machine_model": inputs.get("model"),
        "production_line": row["production_line"],
        "failure_probability": row["failure_probability"],
        "prediction": row["prediction"],
        "feature_time": row["feature_time"].isoformat(sep=" "),
        "instance": inputs,
    }


def _until() -> pd.Timestamp:
    """The newest scored hour. Every time range on the dashboard ends here, not at today."""
    scores = _read("machine_input")
    if scores.empty:
        raise DataUnavailable("No machine has been scored yet. Run the pipeline, then export.")
    return pd.Timestamp(scores["feature_time"].max())


def _events(table: str, machines: pd.DataFrame, until: pd.Timestamp, days: int) -> pd.DataFrame:
    """Rows of an event table for these machines in the range. `days` 0 means everything."""
    rows = _read(table)
    rows = rows[rows["machine_id"].isin(machines["machine_id"]) & (rows["event_time"] <= until)]
    if days:
        rows = rows[rows["event_time"] > until - timedelta(days=days)]
    return rows


def _selected(line: str | None) -> tuple[pd.DataFrame, list[str]]:
    """The machines of one production line (all for None), and every line that exists."""
    machines = _machines()
    lines = sorted(machines["production_line"].dropna().unique().tolist())
    if line:
        machines = machines[machines["production_line"] == line]
    return machines, lines


def _month_days(month: str, until: pd.Timestamp, days: int) -> int | None:
    """Days of this month inside the range, or None when the whole month is. Charts mark these
    months, because a month with four days of data is not a quiet month."""
    period = pd.Period(month, freq="M")
    first, last = period.start_time, min(period.end_time, until)
    if days:
        first = max(first, until - timedelta(days=days))
    covered = (last.normalize() - first.normalize()).days + 1
    return covered if covered < period.days_in_month else None


def _signals(machines: pd.DataFrame, fleet: pd.DataFrame) -> dict[int, list[dict[str, Any]]]:
    """The inputs of each machine that differ most from the other machines right now.

    A plain comparison in standard deviations. It is not an explanation of the model.
    """
    names = [
        name
        for name in fleet.select_dtypes("number").columns
        if name not in SCORE_COLUMNS and fleet[name].std() > 0
    ]
    mean, std = fleet[names].mean(), fleet[names].std()
    result = {}
    for _, row in machines.iterrows():
        distance = ((row[names].astype(float) - mean) / std).dropna()
        top = distance.abs().nlargest(3).index
        result[int(row["machine_id"])] = [
            {
                "input": name,
                "value": round(float(row[name]), 1),
                "usual": round(float(mean[name]), 1),
            }
            for name in top
        ]
    return result


def _by_month(rows: pd.DataFrame, name: str) -> pd.DataFrame:
    month = rows["event_time"].dt.strftime("%Y-%m").rename("month")
    return rows.groupby(month).size().reset_index(name=name)


def _counts(rows: pd.DataFrame, column: str) -> list[dict[str, Any]]:
    counts = rows[column].value_counts().sort_index()
    return [{column: key, "count": int(value)} for key, value in counts.items()]


def _replaced_after_failure(replacements: pd.DataFrame, failures: pd.DataFrame) -> pd.Series:
    """True for a replacement recorded together with a failure of the same component."""
    keys = ["machine_id", "event_time", "component"]
    marked = replacements[keys].merge(
        failures[keys].drop_duplicates(), on=keys, how="left", indicator=True
    )
    return pd.Series((marked["_merge"] == "both").to_numpy(), index=replacements.index)


def overview(line: str | None = None, days: int = DEFAULT_DAYS) -> dict[str, Any]:
    until = _until()
    machines, lines = _selected(line)
    failures = _events("fact_failure", machines, until, days)
    replacements = _events("fact_maintenance", machines, until, days)
    after = int(_replaced_after_failure(replacements, _read("fact_failure")).sum())
    months = _records(_by_month(failures, "failures"))
    for month in months:
        month["partial_days"] = _month_days(month["month"], until, days)
    flagged = machines[machines["prediction"] == "failure"]
    return {
        "data_until": until.isoformat(sep=" "),
        "lines": lines,
        "kpis": {
            "machines": len(machines),
            "at_risk": int((machines["prediction"] == "failure").sum()),
            "failures": len(failures),
            "errors": len(_events("fact_error", machines, until, days)),
            "replacements": len(replacements),
            "replacements_after_failure": after,
        },
        "failures_by_month": months,
        "signals": _signals(flagged, _machines()),
        "machines": [_machine_entry(row) for row in machines.to_dict("records")],
    }


def maintenance(line: str | None = None, days: int = DEFAULT_DAYS) -> dict[str, Any]:
    until = _until()
    machines, _ = _selected(line)
    replacements = _events("fact_maintenance", machines, until, days)
    failures = _events("fact_failure", machines, until, days)
    after = _replaced_after_failure(replacements, _read("fact_failure"))

    months = _by_month(replacements[after], "after_failure").merge(
        _by_month(replacements[~after], "other"), on="month", how="outer"
    )
    months = months.fillna(0).sort_values("month")
    months[["after_failure", "other"]] = months[["after_failure", "other"]].astype(int)

    month_rows = _records(months)
    for month in month_rows:
        month["partial_days"] = _month_days(month["month"], until, days)

    dim = _read("dim_machine")
    dim = dim[dim["is_current"] & dim["machine_id"].isin(machines["machine_id"])]
    per_machine = failures.groupby("machine_id").size()
    ages = []
    low = -1
    for high, label in AGE_GROUPS:
        group = dim[(dim["age_years"] > low) & (dim["age_years"] <= high)]["machine_id"]
        low = high
        if len(group):
            mean = float(per_machine.reindex(group, fill_value=0).mean())
            ages.append({"age": label, "machines": len(group), "per_machine": round(mean, 2)})
    return {
        "data_until": until.isoformat(sep=" "),
        "replacements": {
            "total": len(replacements),
            "after_failure": int(after.sum()),
            "other": int((~after).sum()),
        },
        "replacements_by_month": month_rows,
        "failures_by_component": _counts(failures, "component"),
        "errors_by_type": _counts(_events("fact_error", machines, until, days), "error_id"),
        "failures_by_age": ages,
    }


def machine_history(machine_id: int, days: int = DEFAULT_DAYS) -> list[dict[str, Any]] | None:
    """The last days of one machine, oldest first. None for an unknown machine."""
    daily = _read("agg_machine_daily")
    rows = daily[daily["machine_id"] == machine_id].sort_values("date_day")
    if rows.empty:
        return None
    if days:
        rows = rows.tail(days)
    columns = [
        "date_day",
        "avg_volt",
        "avg_rotate",
        "avg_pressure",
        "avg_vibration",
        "error_count",
        "maintenance_count",
        "failure_count",
    ]
    rows = rows[columns].round(1)
    rows["date_day"] = rows["date_day"].astype(str)
    return _records(rows)


def pipeline_report() -> dict[str, Any]:
    """The report `export` writes about the last pipeline run. Passed through as it is."""
    try:
        return json.loads((export_dir() / "pipeline_report.json").read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise DataUnavailable(
            "pipeline_report.json was not found. Run `python -m factory_pipeline.cli export` "
            "in data_pipeline/."
        ) from exc
    except (OSError, ValueError) as exc:
        raise DataUnavailable("pipeline_report.json could not be read. Export it again.") from exc


def _status(name: str) -> dict[str, Any] | None:
    """A status file of the alert hand-off, or None while nothing has written it."""
    try:
        return json.loads((export_dir() / name).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise DataUnavailable(f"{name} could not be read. Reload in a moment.") from exc


def alerts() -> dict[str, Any]:
    """What the RabbitMQ consumer received, and what is still waiting on either side of it."""
    received = _status("alerts.json")
    outbox = _status("alert_outbox.json")
    alive = False
    if received:
        age = datetime.now(timezone.utc) - datetime.fromisoformat(received["updated_at"])
        alive = age < CONSUMER_STALE_AFTER
    return {
        "consumer_alive": alive,
        "consumer_seen_at": received["updated_at"] if received else None,
        "queue": received["queue"] if received else None,
        "total": received["total"] if received else 0,
        "alerts": received["alerts"] if received else [],
        "outbox": outbox,
    }
