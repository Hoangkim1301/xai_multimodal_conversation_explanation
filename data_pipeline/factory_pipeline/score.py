"""Daily batch scoring: warehouse features in, `ml.fact_prediction` out."""

import hashlib
from datetime import date, datetime, timedelta

import duckdb
import joblib

from factory_pipeline import config, outbox
from factory_pipeline.features import FEATURES


def score(first: date, last: date | None = None) -> int:
    """Score every feature row from `first` to `last`. Re-running replaces, never duplicates."""
    last = last or first
    path = config.MODEL_DIR / "factory_failure_model.pkl"
    model = joblib.load(path)  # only load model files this pipeline wrote itself
    version = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    start = datetime.combine(first, datetime.min.time())
    end = datetime.combine(last, datetime.min.time()) + timedelta(days=1)
    with duckdb.connect(str(config.WAREHOUSE_PATH)) as con:
        rows = con.execute(
            f"select machine_id, feature_time, {', '.join(FEATURES)} "
            "from main_marts.ml_features where feature_time >= ? and feature_time < ?",
            [start, end],
        ).df()
        con.execute("create schema if not exists ml")
        con.execute(
            "create table if not exists ml.fact_prediction ("
            " machine_id integer, feature_time timestamp, model_version varchar,"
            " prediction varchar, failure_probability double, scored_at timestamp,"
            " primary key (machine_id, feature_time, model_version))"
        )
        if rows.empty:
            return 0
        failure = list(model.classes_).index("failure")
        result = rows[["machine_id", "feature_time"]].copy()
        result["model_version"] = version
        result["prediction"] = model.predict(rows[FEATURES])
        result["failure_probability"] = model.predict_proba(rows[FEATURES])[:, failure]
        result["scored_at"] = datetime.now()
        con.register("result", result)
        # One transaction: a stored failure prediction always has its alert in the outbox.
        con.begin()
        con.execute("insert or replace into ml.fact_prediction select * from result")
        outbox.enqueue(con, result)
        con.commit()
    return len(result)
