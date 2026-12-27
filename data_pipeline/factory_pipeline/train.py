"""Train the failure model on a time split and write the files the SIMXAI agent can load."""

import json
from datetime import datetime

import duckdb
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from factory_pipeline import config
from factory_pipeline.features import CATEGORICAL, CLASSES, FEATURES, LABEL

TEST_START = datetime(2015, 10, 1)
# Leave a 24 hour gap: the label of a training row must not look into the test period.
TRAIN_END = datetime(2015, 9, 30)


def load_labelled() -> pd.DataFrame:
    with duckdb.connect(str(config.WAREHOUSE_PATH), read_only=True) as con:
        frame = con.execute(
            f"select feature_time, {', '.join(FEATURES)}, {LABEL} "
            f"from main_marts.ml_features where {LABEL} is not null "
            "order by feature_time, machine_id"
        ).df()
    frame["target"] = np.where(frame.pop(LABEL) == 1, "failure", "no_failure")
    return frame


def evaluate(model: Pipeline, test: pd.DataFrame) -> dict[str, float]:
    predicted = model.predict(test[FEATURES])
    truth = test["target"] == "failure"
    probability = model.predict_proba(test[FEATURES])[:, list(model.classes_).index("failure")]
    return {
        "test_rows": int(len(test)),
        "failure_share": round(float(truth.mean()), 4),
        "accuracy": round(float((predicted == test["target"]).mean()), 4),
        "always_no_failure_accuracy": round(float(1 - truth.mean()), 4),
        "precision_failure": round(float(precision_score(truth, predicted == "failure")), 4),
        "recall_failure": round(float(recall_score(truth, predicted == "failure")), 4),
        "average_precision": round(float(average_precision_score(truth, probability)), 4),
    }


def build_model() -> Pipeline:
    """The untrained pipeline, shared by training and the walk-forward check."""
    return Pipeline(
        [
            (
                "encode",
                ColumnTransformer(
                    [("model", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)],
                    remainder="passthrough",
                ),
            ),
            (
                "forest",
                RandomForestClassifier(
                    n_estimators=80,
                    max_depth=14,
                    min_samples_leaf=5,
                    random_state=0,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def train() -> dict[str, float]:
    data = load_labelled()
    train_rows = data[data["feature_time"] < TRAIN_END]
    test_rows = data[data["feature_time"] >= TEST_START]
    model = build_model()
    model.fit(train_rows[FEATURES], train_rows["target"])
    metrics = evaluate(model, test_rows)

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.set_params(forest__n_jobs=1)  # single rows are faster without a thread pool
    joblib.dump(model, config.MODEL_DIR / "factory_failure_model.pkl", compress=3)

    # A small stratified sample of the TRAINING period for SHAP, LIME and DiCE in the agent.
    sample = train_rows.groupby("target").sample(frac=5000 / len(train_rows), random_state=0)
    sample[FEATURES + ["target"]].to_csv(config.MODEL_DIR / "training.csv", index=False)

    _write_card(model, train_rows, test_rows, metrics)
    (config.MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def _write_card(model, train_rows, test_rows, metrics) -> None:
    examples = test_rows.groupby("target").head(2)[FEATURES]
    metadata = {
        "name": "Factory machine failure (24h)",
        "model_type": "classifier",
        "algorithm": "RandomForestClassifier, 80 trees, max_depth 14, model one-hot encoded",
        "description": (
            "Predicts whether a machine in a simulated factory has a component failure in "
            "the next 24 hours, from 3h and 24h sensor statistics, recent error counts and "
            "days since each component was replaced. Data: Microsoft Azure Predictive "
            "Maintenance (simulated)."
        ),
        "training_notes": (
            f"Time split: trained on {len(train_rows)} rows before {TRAIN_END:%Y-%m-%d}, "
            f"tested on {len(test_rows)} rows from {TEST_START:%Y-%m-%d}. Test metrics: "
            f"{json.dumps(metrics)}. scikit-learn {sklearn.__version__}."
        ),
        "dataset": {
            "name": "Azure Predictive Maintenance, 3 hourly features",
            "target_column": "target",
            "target_classes": [str(c) for c in model.classes_] or CLASSES,
            "feature_specs": [
                {"name": name, "dtype": "category" if name in CATEGORICAL else "float"}
                for name in FEATURES
            ],
        },
    }
    (config.MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))
    examples.to_json(config.MODEL_DIR / "example_instances.json", orient="records", indent=2)
