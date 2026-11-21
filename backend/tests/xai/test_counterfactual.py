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


# ---------------------------------------------------------------------------
# Mixed numeric/categorical rows (DataFrame pipelines with name-based columns)
# ---------------------------------------------------------------------------


@pytest.fixture
def mixed_setup():
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.tree import DecisionTreeClassifier as Tree

    frame = pd.DataFrame(
        {
            "size": [1, 2, 3, 8, 9, 10, 1, 9],
            "color": ["red", "red", "red", "blue", "blue", "blue", "blue", "red"],
        }
    )
    labels = ["small", "small", "small", "large", "large", "large", "small", "large"]
    pipeline = Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    [("cat", OneHotEncoder(handle_unknown="ignore"), ["color"])],
                    remainder="passthrough",
                ),
            ),
            ("clf", Tree(random_state=0)),
        ]
    )
    pipeline.fit(frame, labels)
    return pipeline, frame, ["size", "color"]


class TestCounterfactualMixedTypes:
    def test_counterfactual_for_string_columns_is_verified_by_the_model(self, mixed_setup):
        import pandas as pd

        model, frame, names = mixed_setup
        instance = {"size": 2, "color": "red"}

        result = CounterfactualExplainer().explain(
            model,
            instance,
            target_class="large",
            training_data=frame[names].values,
            feature_names=names,
        )

        assert "error" not in result, result.get("error")
        assert result["original_prediction"] == "small"
        assert result["counterfactuals"], "expected at least one counterfactual"
        for cf in result["counterfactuals"]:
            changed = {
                **instance,
                **{k: v["counterfactual"] for k, v in cf["feature_changes"].items()},
            }
            assert model.predict(pd.DataFrame([changed]))[0] == "large"

    def test_counterfactual_without_training_data_explains_why_it_is_empty(self, mixed_setup):
        model, _, names = mixed_setup

        result = CounterfactualExplainer().explain(
            model,
            {"size": 2, "color": "red"},
            target_class="large",
            training_data=None,
            feature_names=names,
        )

        assert result["counterfactuals"] == []
        assert "training data" in result["warning"]

    def test_stability_search_handles_string_columns(self, mixed_setup):
        model, frame, names = mixed_setup

        result = CounterfactualExplainer().stability_search(
            model, {"size": 2, "color": "red"}, feature_names=names, training_data=frame
        )

        assert result["current_prediction"] == "small"
        features = {e["feature"] for e in result["stable_features"] + result["sensitive_features"]}
        assert features == {"size", "color"}


def test_stability_search_handles_numeric_pipeline_selecting_columns_by_name():
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0] * 5, "b": [4.0, 3.0, 2.0, 1.0] * 5})
    labels = ["low" if a < 2.5 else "high" for a in frame["a"]]
    model = Pipeline(
        [
            ("prep", ColumnTransformer([("num", StandardScaler(), ["a", "b"])])),
            ("clf", DecisionTreeClassifier(random_state=0)),
        ]
    ).fit(frame, labels)

    result = CounterfactualExplainer().stability_search(
        model, {"a": 1.0, "b": 4.0}, feature_names=["a", "b"], training_data=frame
    )

    assert result["current_prediction"] == "low"
    assert {f["feature"] for f in result["stable_features"] + result["sensitive_features"]} == {
        "a",
        "b",
    }


def test_counterfactual_ignores_training_rows_with_missing_values(mixed_setup):
    import numpy as np

    model, frame, names = mixed_setup
    training = frame[names].copy()
    training.loc[0, "size"] = np.nan

    result = CounterfactualExplainer().explain(
        model,
        {"size": 2, "color": "red"},
        target_class="large",
        training_data=training,
        feature_names=names,
    )

    assert "error" not in result, result.get("error")
    assert result["counterfactuals"]
