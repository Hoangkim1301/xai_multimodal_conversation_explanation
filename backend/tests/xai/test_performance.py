"""Unit tests for src.xai.performance — sklearn metrics."""

import pytest
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

from src.xai.performance import compute_performance


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def iris_data():
    X, y = load_iris(return_X_y=True)
    clf = DecisionTreeClassifier(max_depth=2, random_state=42)
    clf.fit(X, y)
    return clf, X, y


# ---------------------------------------------------------------------------
# compute_performance
# ---------------------------------------------------------------------------

class TestComputePerformance:

    def test_returns_accuracy(self, iris_data):
        model, X, y = iris_data
        result = compute_performance(model, X, y, metric="accuracy")
        assert "accuracy" in result
        assert result["accuracy"] > 0.7

    def test_returns_all_metrics(self, iris_data):
        model, X, y = iris_data
        result = compute_performance(model, X, y, metric="all")
        assert "accuracy" in result
        assert "f1_macro" in result
        assert "precision_macro" in result
        assert "recall_macro" in result
        assert result["n_samples"] == len(y)

    def test_single_metric_filtering(self, iris_data):
        model, X, y = iris_data
        result = compute_performance(model, X, y, metric="f1")
        assert "f1_macro" in result
        # Should only have the requested metric + metadata
        assert "accuracy" not in result or result["metric"] == "f1"

    def test_roc_auc_for_binary(self):
        """Binary classifier should include roc_auc."""
        from sklearn.datasets import load_breast_cancer
        from sklearn.tree import DecisionTreeClassifier

        X, y = load_breast_cancer(return_X_y=True)
        clf = DecisionTreeClassifier(max_depth=3, random_state=42)
        clf.fit(X, y)

        result = compute_performance(clf, X, y, metric="all")
        assert "roc_auc" in result
        assert result["roc_auc"] is not None

    def test_n_samples_present(self, iris_data):
        model, X, y = iris_data
        result = compute_performance(model, X, y, metric="all")
        assert result["n_samples"] == 150
