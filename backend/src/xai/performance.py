"""Model performance computation — sklearn metrics."""

from typing import Any


def compute_performance(
    model: Any,
    X: Any,
    y: Any,
    metric: str = "all",
    classes: list[str] | None = None,
    model_type: str | None = None,
) -> dict:
    """Compute model performance metrics.

    Args:
        model: Sklearn classifier.
        X: Feature matrix.
        y: True labels.
        metric: One of "all", "accuracy", "f1", "precision", "recall", "roc_auc".
        classes: Class labels for named output.

    Returns:
        Dict with metric name -> float value keys.
    """

    def compute_performance(
        model: Any,
        X: Any,
        y: Any,
        metric: str = "all",
        classes: list[str] | None = None,
        model_type: str | None = None,
    ) -> dict:
        """Compute model performance metrics.

        Args:
            model: Sklearn classifier or regressor.
            X: Feature matrix.
            y: True labels or target values.
            metric: Requested metric or "all".
            classes: Class labels for named output.
            model_type: "classifier" or "regressor".

        Returns:
            Dict with metric name -> float value keys.
        """
    resolved_model_type = model_type

    if resolved_model_type not in {"classifier", "regressor"}:
        resolved_model_type = (
            "classifier"
            if hasattr(model, "classes_") or hasattr(model, "predict_proba")
            else "regressor"
        )

    if resolved_model_type == "regressor":
        import math

        from sklearn.metrics import (
            mean_absolute_error,
            mean_squared_error,
            r2_score,
        )

        valid_metrics = {"all", "mae", "mse", "rmse", "r2"}

        if metric not in valid_metrics:
            return {
                "error": (
                    f"Metric '{metric}' is not supported for a regressor. "
                    "Supported metrics: all, mae, mse, rmse, r2."
                )
            }

        try:
            y_pred = model.predict(X)
        except Exception as exc:
            return {"error": f"Performance prediction failed: {exc}"}

        metrics_to_compute = (
            [metric]
            if metric != "all"
            else ["mae", "mse", "rmse", "r2"]
        )

        results: dict[str, Any] = {}

        if "mae" in metrics_to_compute:
            results["mae"] = round(
                float(mean_absolute_error(y, y_pred)),
                4,
            )

        mse_value = None

        if "mse" in metrics_to_compute or "rmse" in metrics_to_compute:
            mse_value = float(mean_squared_error(y, y_pred))

        if "mse" in metrics_to_compute:
            results["mse"] = round(mse_value, 4)

        if "rmse" in metrics_to_compute:
            results["rmse"] = round(math.sqrt(mse_value), 4)

        if "r2" in metrics_to_compute:
            results["r2"] = round(
                float(r2_score(y, y_pred)),
                4,
            )

        results["n_samples"] = int(len(y))
        results["metric"] = metric if metric != "all" else None
        results["model_type"] = "regressor"

        return results
# ---

    import numpy as np
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        precision_score,
        recall_score,
    )

    valid_metrics = {
        "all",
        "accuracy",
        "f1",
        "precision",
        "recall",
        "roc_auc",
    }

    if metric not in valid_metrics:
        return {
            "error": (
                f"Metric '{metric}' is not supported for a classifier. "
                "Supported metrics: all, accuracy, f1, precision, recall, roc_auc."
            )
        }

    try:
        y_pred = model.predict(X)
    except Exception as exc:
        return {"error": f"Performance prediction failed: {exc}"}

    results: dict[str, Any] = {}

    metrics_to_compute = (
        [metric] if metric != "all"
        else ["accuracy", "f1", "precision", "recall", "roc_auc"]
    )

    if "accuracy" in metrics_to_compute:
        results["accuracy"] = round(float(accuracy_score(y, y_pred)), 4)

    if "f1" in metrics_to_compute:
        results["f1_macro"] = round(
            float(f1_score(y, y_pred, average="macro", zero_division=0)), 4
        )

    if "precision" in metrics_to_compute:
        results["precision_macro"] = round(
            float(precision_score(y, y_pred, average="macro", zero_division=0)), 4
        )

    if "recall" in metrics_to_compute:
        results["recall_macro"] = round(
            float(recall_score(y, y_pred, average="macro", zero_division=0)), 4
        )

    if "roc_auc" in metrics_to_compute and hasattr(model, "predict_proba"):
        from sklearn.metrics import roc_auc_score

        try:
            y_proba = model.predict_proba(X)
            if y_proba.shape[1] == 2:
                results["roc_auc"] = round(
                    float(roc_auc_score(y, y_proba[:, 1])), 4
                )
            else:
                results["roc_auc_macro"] = round(
                    float(
                        roc_auc_score(
                            y, y_proba, multi_class="ovr", average="macro"
                        )
                    ),
                    4,
                )
        except ValueError:
            results["roc_auc"] = None  # not enough classes in y

    results["n_samples"] = int(len(y))
    results["metric"] = metric if metric != "all" else None
    results["model_type"] = "classifier"

    return results
