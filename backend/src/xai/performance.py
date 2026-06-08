"""Model performance computation — sklearn metrics."""

from typing import Any


def compute_performance(
    model: Any,
    X: Any,
    y: Any,
    metric: str = "all",
    classes: list[str] | None = None,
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
    import numpy as np
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        precision_score,
        recall_score,
    )

    y_pred = model.predict(X)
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

    return results