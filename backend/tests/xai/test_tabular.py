"""Unit tests for src.xai.tabular — SHAP + LIME dispatch."""

import pickle

import pandas as pd
import pytest
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from src.xai.tabular import TabularExplainer


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def iris_model():
    """Train a tiny DecisionTree on Iris data."""
    X, y = load_iris(return_X_y=True)
    clf = DecisionTreeClassifier(max_depth=2, random_state=42)
    clf.fit(X, y)
    return clf


@pytest.fixture
def iris_features():
    return ["sepal_length", "sepal_width", "petal_length", "petal_width"]


@pytest.fixture
def iris_instance(iris_features):
    return {f: v for f, v in zip(iris_features, [5.1, 3.5, 1.4, 0.2])}


@pytest.fixture
def iris_model_string_labels():
    X, y = load_iris(return_X_y=True)
    labels = np.array(["setosa", "versicolor", "virginica"])[y]
    clf = LogisticRegression(max_iter=200, random_state=42)
    clf.fit(X, labels)
    return clf


# ---------------------------------------------------------------------------
# SHAP local explanation
# ---------------------------------------------------------------------------

class TestTabularExplainerLocal:

    def test_shap_tree_explainer_returns_contributions(
        self, iris_model, iris_instance, iris_features
    ):
        explainer = TabularExplainer()
        result = explainer.explain(
            iris_model, iris_instance, feature_names=iris_features
        )

        assert "error" not in result, f"Got error: {result.get('error')}"
        assert result["method"] == "shap"
        assert "feature_importances" in result
        assert len(result["feature_importances"]) == 4
        # Top features should be sorted by absolute value
        abs_vals = [abs(v) for v in result["feature_importances"].values()]
        assert abs_vals == sorted(abs_vals, reverse=True)

    def test_shap_returns_predicted_label(
        self, iris_model, iris_instance, iris_features
    ):
        explainer = TabularExplainer()
        result = explainer.explain(
            iris_model, iris_instance, feature_names=iris_features
        )

        assert result["predicted_label"] in {"0", "1", "2"}

    def test_lime_returns_string_class_label(
        self, iris_model_string_labels, iris_instance, iris_features
    ):
        explainer = TabularExplainer()
        result = explainer.explain(
            iris_model_string_labels,
            iris_instance,
            training_data=None,
            method="lime",
            feature_names=iris_features,
        )

        assert "error" not in result, f"Got error: {result.get('error')}"
        assert result["predicted_label"] in {"setosa", "versicolor", "virginica"}

    def test_shap_returns_plot_json(
        self, iris_model, iris_instance, iris_features
    ):
        import json

        explainer = TabularExplainer()
        result = explainer.explain(
            iris_model, iris_instance, feature_names=iris_features
        )

        assert "plot_json" in result
        # Must be JSON-serializable
        json.dumps(result["plot_json"])

    def test_shap_returns_top_positive_and_negative(
        self, iris_model, iris_instance, iris_features
    ):
        explainer = TabularExplainer()
        result = explainer.explain(
            iris_model, iris_instance, feature_names=iris_features
        )

        assert "top_positive" in result
        assert "top_negative" in result


# ---------------------------------------------------------------------------
# LIME fallback
# ---------------------------------------------------------------------------

class TestTabularExplainerLIME:

    def test_lime_works_without_training_data(
        self, iris_model, iris_instance, iris_features
    ):
        explainer = TabularExplainer()
        result = explainer.explain(
            iris_model,
            iris_instance,
            training_data=None,
            method="lime",
            feature_names=iris_features,
        )

        assert "error" not in result, f"Got error: {result.get('error')}"
        assert result["method"] == "lime"
        assert "feature_importances" in result

    def test_auto_falls_back_to_lime_when_no_training_data(
        self, iris_model, iris_instance, iris_features
    ):
        """Force a non-tree model scenario where SHAP needs training data."""
        from sklearn.linear_model import LogisticRegression

        X, y = load_iris(return_X_y=True)
        lr = LogisticRegression(max_iter=200, random_state=42).fit(X, y)

        explainer = TabularExplainer()
        result = explainer.explain(
            lr,
            iris_instance,
            training_data=None,
            method="auto",
            feature_names=iris_features,
        )

        # Should succeed — either via LIME fallback or SHAP LinearExplainer
        assert "error" not in result or "Training data required" not in result.get("error", "")


# ---------------------------------------------------------------------------
# Global explanation
# ---------------------------------------------------------------------------

class TestTabularExplainerGlobal:

    def test_global_explanation_with_training_data(
        self, iris_model, iris_features
    ):
        X, _ = load_iris(return_X_y=True)
        explainer = TabularExplainer()
        result = explainer.global_explain(
            iris_model, X, feature_names=iris_features
        )

        assert "error" not in result, f"Got error: {result.get('error')}"
        assert "top_features" in result
        assert len(result["top_features"]) == 4

    def test_global_explanation_without_training_data_falls_back(
        self, iris_model, iris_features
    ):
        explainer = TabularExplainer()
        result = explainer.global_explain(
            iris_model, None, feature_names=iris_features
        )

        # Should use feature_importances_ fallback
        assert "error" not in result, f"Got error: {result.get('error')}"
        assert result["method"] == "feature_importances_"
        assert "top_features" in result

    def test_global_plot_json_serializable(
        self, iris_model, iris_features
    ):
        import json

        X, _ = load_iris(return_X_y=True)
        explainer = TabularExplainer()
        result = explainer.global_explain(
            iris_model, X, feature_names=iris_features
        )

        json.dumps(result["plot_json"])
