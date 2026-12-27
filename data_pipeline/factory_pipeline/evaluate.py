"""Walk-forward check: retrain for every month on the past only, then test on that month.

A simple rule is scored on the same rows, so the model has something to beat.
"""

import json
from datetime import datetime, timedelta

import pandas as pd

from factory_pipeline import config
from factory_pipeline.features import FEATURES
from factory_pipeline.train import build_model, load_labelled

RESULT = "walk_forward.json"
RULE = "Flag a machine with two or more different error codes in the last 24 hours"
ERRORS = [name for name in FEATURES if name.startswith("error")]


def rule_flags(rows: pd.DataFrame) -> pd.Series:
    return (rows[ERRORS] > 0).sum(axis=1) >= 2


def scores(flagged: pd.Series, failed: pd.Series) -> dict:
    caught = int((flagged & failed).sum())
    return {
        "caught": caught,
        "missed": int((~flagged & failed).sum()),
        "false_alarms": int((flagged & ~failed).sum()),
        "precision": round(caught / int(flagged.sum()), 4) if flagged.any() else None,
        "recall": round(caught / int(failed.sum()), 4) if failed.any() else None,
    }


def walk_forward(data: pd.DataFrame) -> list[dict]:
    """One entry per full month after the first. The last, incomplete month is left out."""
    months = pd.period_range(data["feature_time"].min(), data["feature_time"].max(), freq="M")
    result = []
    for month in months[1:-1]:
        start, end = month.start_time, (month + 1).start_time
        # 24 hour gap: the label of a training row must not look into the test month.
        train = data[data["feature_time"] < start - timedelta(hours=24)]
        test = data[(data["feature_time"] >= start) & (data["feature_time"] < end)]
        failed = test["target"] == "failure"
        if test.empty or train["target"].nunique() < 2:
            continue
        model = build_model().fit(train[FEATURES], train["target"])
        flagged = pd.Series(model.predict(test[FEATURES]) == "failure", index=test.index)
        result.append(
            {
                "month": str(month),
                "train_rows": len(train),
                "test_rows": len(test),
                "model": scores(flagged, failed),
                "rule": scores(rule_flags(test), failed),
            }
        )
    return result


def evaluate_months() -> list[dict]:
    months = walk_forward(load_labelled())
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    body = {
        "generated_at": datetime.now().isoformat(sep=" ", timespec="seconds"),
        "rule": RULE,
        "months": months,
    }
    (config.MODEL_DIR / RESULT).write_text(json.dumps(body, indent=2), encoding="utf-8")
    return months
