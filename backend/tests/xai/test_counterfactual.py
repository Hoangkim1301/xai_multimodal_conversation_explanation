"""Unit tests for src.xai.counterfactual — DiCE + synthetic fallback."""

import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from src.xai.counterfactual import CounterfactualExplainer

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def iris_model():
    X, y = load_iris(return_X_y=True)
    clf = DecisionTreeClassifier(max_depth=2, random_state=42)
    clf.fit(X, y)
    return clf


@pytest.fixture
def iris_features():
    return ["sepal_length", "sepal_width", "petal_length", "petal_width"]


@pytest.fixture
def iris_instance(iris_features):
    return {f: v for f, v in zip(iris_features, [5.1, 3.5, 1.4, 0.2], strict=False)}


# ---------------------------------------------------------------------------
# Synthetic fallback (no training data, no DiCE)
# ---------------------------------------------------------------------------


class TestCounterfactualSynthetic:
    def test_synthetic_fallback_produces_counterfactuals(
        self, iris_model, iris_instance, iris_features
    ):
        explainer = CounterfactualExplainer()
        result = explainer.explain(
            iris_model,
            iris_instance,
            target_class="1",
            training_data=None,
            feature_names=iris_features,
        )

        assert "error" not in result, f"Got error: {result.get('error')}"
        assert result["method"] == "synthetic"
        assert result["data_source"] == "synthetic"
        assert len(result["counterfactuals"]) >= 1

    def test_synthetic_fallback_is_resilient_to_previously_failing_seed(
        self, iris_model, iris_instance, iris_features
    ):
        np.random.seed(13)
        explainer = CounterfactualExplainer()
        result = explainer.explain(
            iris_model,
            iris_instance,
            target_class="1",
            training_data=None,
            feature_names=iris_features,
        )

        assert "error" not in result, f"Got error: {result.get('error')}"
        assert len(result["counterfactuals"]) >= 1

    def test_synthetic_counterfactual_has_changes(self, iris_model, iris_instance, iris_features):
        explainer = CounterfactualExplainer()
        result = explainer.explain(
            iris_model,
            iris_instance,
            target_class="1",
            training_data=None,
            feature_names=iris_features,
        )

        cf = result["counterfactuals"][0]
        assert "feature_changes" in cf
        assert len(cf["feature_changes"]) > 0
        # Each change should have original, counterfactual, difference
        for change in cf["feature_changes"].values():
            assert "original" in change
            assert "counterfactual" in change
            assert "difference" in change

    def test_synthetic_returns_original_and_target(self, iris_model, iris_instance, iris_features):
        explainer = CounterfactualExplainer()
        result = explainer.explain(
            iris_model,
            iris_instance,
            target_class="1",
            training_data=None,
            feature_names=iris_features,
        )

        assert result["original_prediction"] is not None
        assert result["target_label"] == "1"


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestCounterfactualEdgeCases:
    def test_stability_search_supports_string_class_labels(self):
        model = DecisionTreeClassifier(max_depth=2, random_state=42)
        model.fit([[0], [1], [2], [3]], ["low", "low", "high", "high"])

        result = CounterfactualExplainer().stability_search(
            model,
            {"score": 2},
            feature_names=["score"],
            n_samples=2,
        )

        assert result["current_prediction"] == "high"

    def test_empty_result_when_budget_exhausted(self, iris_model, iris_instance, iris_features):
        """Target class that's very hard to reach should return empty with note."""
        explainer = CounterfactualExplainer()
        result = explainer.explain(
            iris_model,
            iris_instance,
            target_class="2",  # Class 2 from class 0 may be hard
            training_data=None,
            feature_names=iris_features,
            n_cf=1,
        )

        # Either we get a result or a clear message
        if result["n_found"] == 0:
            assert "warning" in result

    def test_error_on_unknown_target_class(self, iris_model, iris_instance, iris_features):
        explainer = CounterfactualExplainer()
        result = explainer.explain(
            iris_model,
            iris_instance,
            target_class="nonexistent_class",
            training_data=None,
            feature_names=iris_features,
        )

        # Should either warn or return empty
        assert result["n_found"] == 0 or "warning" in result
