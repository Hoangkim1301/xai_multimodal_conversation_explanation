"""`pipeline_report.json`: what the last run processed, rejected and tested, and how good the
model was on data it did not train on. Written by `export`, read by the SIMXAI dashboard.
"""

import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

import duckdb
import joblib
import pandas as pd
import pyarrow.dataset as ds

from factory_pipeline import config, lake
from factory_pipeline.features import FEATURES
from factory_pipeline.train import TEST_START

RUN_RESULTS = "dbt_run_results.json"
# Lake table, the warehouse table it ends up in, and the columns that identify one real event.
EVENT_TABLES = (
    ("telemetry", "fact_telemetry", ["machine_id", "event_time"]),
    ("errors", "fact_error", ["machine_id", "event_time", "error_id"]),
    ("maintenance", "fact_maintenance", ["machine_id", "event_time", "component"]),
    ("failures", "fact_failure", ["machine_id", "event_time", "component"]),
)
LATE_AFTER = pd.Timedelta(hours=24)


def _raw(name: str, columns: list[str]) -> pd.DataFrame:
    filesystem, base = lake.filesystem(config.LAKE_URI)
    data = ds.dataset(f"{base}/raw/{name}", filesystem=filesystem, format="parquet")
    return data.to_table(columns=columns).to_pandas()


def _sources(con: duckdb.DuckDBPyConnection) -> list[dict]:
    """Per event table: rows that arrived, and what staging did with them."""
    result = []
    for name, target, key in EVENT_TABLES:
        extra = ["rotate"] if name == "telemetry" else []
        rows = _raw(name, key + ["ingested_at"] + extra)
        rejected = 0
        if extra:
            broken = rows["rotate"].isna() | (rows["rotate"] < 0)
            rejected = int(broken.sum())
            rows = rows[~broken]
        unique = rows.drop_duplicates(key)
        result.append(
            {
                "table": name,
                "arrived": len(rows) + rejected,
                "rejected": rejected,
                "duplicates": len(rows) - len(unique),
                "late": int((unique["ingested_at"] - unique["event_time"] >= LATE_AFTER).sum()),
                "loaded": con.execute(f"select count(*) from main_marts.{target}").fetchone()[0],
            }
        )
    return result


def _checks() -> list[dict]:
    """The dbt tests of the last `dbt build`, as copied next to the warehouse by the CLI."""
    path = config.DATA_DIR / RUN_RESULTS
    if not path.exists():
        return []
    results = json.loads(path.read_text(encoding="utf-8")).get("results", [])
    return [
        {"name": r["unique_id"].split(".")[2], "status": r["status"]}
        for r in results
        if r["unique_id"].startswith("test.")
    ]


def _machine_moves(con: duckdb.DuckDBPyConnection) -> list[dict]:
    rows = con.execute(
        "select machine_id, previous, production_line, valid_from from ("
        " select machine_id, production_line, valid_from, lag(production_line) over "
        " (partition by machine_id order by valid_from) as previous from main_marts.dim_machine)"
        " where previous is not null and previous <> production_line order by valid_from"
    ).fetchall()
    return [
        {"machine_id": m, "from_line": old, "to_line": new, "at": at.date().isoformat()}
        for m, old, new, at in rows
    ]


def _model(con: duckdb.DuckDBPyConnection) -> dict | None:
    """Stored predictions of the current model against what happened, from the test period on."""
    path = config.MODEL_DIR / "factory_failure_model.pkl"
    if not path.exists():
        return None
    version = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    rows = con.execute(
        "select p.feature_time, p.prediction = 'failure' as flagged, "
        "f.failure_next_24h = 1 as failed "
        "from ml.fact_prediction p join main_marts.ml_features f using (machine_id, feature_time) "
        "where p.model_version = ? and p.feature_time >= ? and f.failure_next_24h is not null",
        [version, TEST_START],
    ).df()
    if rows.empty:
        return None
    rows["caught"] = rows["flagged"] & rows["failed"]
    rows["missed"] = ~rows["flagged"] & rows["failed"]
    rows["false_alarms"] = rows["flagged"] & ~rows["failed"]
    counted = ["caught", "missed", "false_alarms"]
    totals = {name: int(rows[name].sum()) for name in counted}
    totals["quiet"] = len(rows) - sum(totals.values())
    week = rows["feature_time"].dt.to_period("W").dt.start_time.dt.strftime("%Y-%m-%d")
    by_week = rows.groupby(week)[counted].sum().reset_index()

    model = joblib.load(path)  # only load model files this pipeline wrote itself
    importance: dict[str, float] = {}
    names = model.named_steps["encode"].get_feature_names_out()
    for name, value in zip(names, model.named_steps["forest"].feature_importances_):
        # "model__model_model3" is one column of the one-hot encoded machine type.
        plain = name.split("__", 1)[1]
        plain = plain if plain in FEATURES else "model"
        importance[plain] = importance.get(plain, 0.0) + float(value)
    top = sorted(importance.items(), key=lambda item: -item[1])[:8]

    flagged = totals["caught"] + totals["false_alarms"]
    failed = totals["caught"] + totals["missed"]
    return {
        "version": version,
        "from": rows["feature_time"].min().date().isoformat(),
        "to": rows["feature_time"].max().date().isoformat(),
        "rows": len(rows),
        "outcomes": totals,
        "precision": round(totals["caught"] / flagged, 4) if flagged else None,
        "recall": round(totals["caught"] / failed, 4) if failed else None,
        "by_week": [
            {"week": r["feature_time"], **{name: int(r[name]) for name in counted}}
            for r in by_week.to_dict("records")
        ],
        "importance": [{"feature": name, "share": round(share, 4)} for name, share in top],
    }


def build_report(target: Path | None = None) -> Path:
    target = target or config.EXPORT_DIR / "pipeline_report.json"
    with duckdb.connect(str(config.WAREHOUSE_PATH), read_only=True) as con:
        report = {
            "generated_at": datetime.now().isoformat(sep=" ", timespec="seconds"),
            "airflow_url": os.environ.get("AIRFLOW_URL", "http://localhost:18780"),
            "sources": _sources(con),
            "warehouse": {
                name: con.execute(f"select count(*) from {table}").fetchone()[0]
                for name, table in (
                    ("feature_rows", "main_marts.ml_features"),
                    ("daily_rows", "main_marts.agg_machine_daily"),
                    ("predictions", "ml.fact_prediction"),
                )
            },
            "checks": _checks(),
            "machine_moves": _machine_moves(con),
            "model": _model(con),
        }
    target.parent.mkdir(parents=True, exist_ok=True)
    # Replace in one step, so the dashboard never reads a half written file.
    draft = target.with_suffix(".tmp")
    draft.write_text(json.dumps(report, indent=2), encoding="utf-8")
    draft.replace(target)
    return target
