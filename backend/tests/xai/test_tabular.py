"""Unit tests for src.xai.tabular — SHAP + LIME dispatch."""

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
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
    return {f: v for f, v in zip(iris_features, [5.1, 3.5, 1.4, 0.2], strict=False)}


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
        result = explainer.explain(iris_model, iris_instance, feature_names=iris_features)

        assert "error" not in result, f"Got error: {result.get('error')}"
        assert result["method"] == "shap"
        assert "feature_importances" in result
        assert len(result["feature_importances"]) == 4
        # Top features should be sorted by absolute value
        abs_vals = [abs(v) for v in result["feature_importances"].values()]
        assert abs_vals == sorted(abs_vals, reverse=True)

    def test_shap_returns_predicted_label(self, iris_model, iris_instance, iris_features):
        explainer = TabularExplainer()
        result = explainer.explain(iris_model, iris_instance, feature_names=iris_features)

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

    def test_shap_returns_plot_json(self, iris_model, iris_instance, iris_features):
        import json

        explainer = TabularExplainer()
        result = explainer.explain(iris_model, iris_instance, feature_names=iris_features)

        assert "plot_json" in result
        # Must be JSON-serializable
        json.dumps(result["plot_json"])

    def test_shap_returns_top_positive_and_negative(self, iris_model, iris_instance, iris_features):
        explainer = TabularExplainer()
        result = explainer.explain(iris_model, iris_instance, feature_names=iris_features)

        assert "top_positive" in result
        assert "top_negative" in result


# ---------------------------------------------------------------------------
# LIME fallback
# ---------------------------------------------------------------------------


class TestTabularExplainerLIME:
    def test_lime_works_without_training_data(self, iris_model, iris_instance, iris_features):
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


class TestTabularExplainerMixedCategorical:
    def test_pipeline_with_raw_categorical_strings_works(
        self,
    ):
        df = pd.DataFrame(
            [
                {"color": "red", "size": "small", "age": 25, "income": 32000},
                {"color": "blue", "size": "large", "age": 40, "income": 58000},
                {"color": "green", "size": "small", "age": 31, "income": 45000},
                {"color": "red", "size": "medium", "age": 28, "income": 39000},
                {"color": "blue", "size": "medium", "age": 52, "income": 72000},
                {"color": "green", "size": "large", "age": 46, "income": 64000},
            ]
        )
        y = np.array([0, 1, 0, 0, 1, 1])

        model = Pipeline(
            [
                (
                    "preprocessor",
                    ColumnTransformer(
                        [
                            (
                                "categorical",
                                OneHotEncoder(handle_unknown="ignore"),
                                ["color", "size"],
                            ),
                            ("numeric", "passthrough", ["age", "income"]),
                        ]
                    ),
                ),
                ("classifier", RandomForestClassifier(random_state=42, n_estimators=20)),
            ]
        )
        model.fit(df, y)

        explainer = TabularExplainer()
        result = explainer.explain(
            model,
            df.iloc[0].to_dict(),
            training_data=df,
            method="auto",
            feature_names=list(df.columns),
        )

        assert "error" not in result, f"Got error: {result.get('error')}"
        assert result["method"] in ("shap", "lime")
        assert result["predicted_label"] in {"0", "1"}
        assert len(result["feature_importances"]) == 4


# ---------------------------------------------------------------------------
# Global explanation
# ---------------------------------------------------------------------------


class TestTabularExplainerGlobal:
    def test_global_explanation_with_training_data(self, iris_model, iris_features):
        X, _ = load_iris(return_X_y=True)
        explainer = TabularExplainer()
        result = explainer.global_explain(iris_model, X, feature_names=iris_features)

        assert "error" not in result, f"Got error: {result.get('error')}"
        assert "top_features" in result
        assert len(result["top_features"]) == 4

    def test_global_explanation_without_training_data_falls_back(self, iris_model, iris_features):
        explainer = TabularExplainer()
        result = explainer.global_explain(iris_model, None, feature_names=iris_features)

        # Should use feature_importances_ fallback
        assert "error" not in result, f"Got error: {result.get('error')}"
        assert result["method"] == "feature_importances_"
        assert "top_features" in result

    def test_global_plot_json_serializable(self, iris_model, iris_features):
        import json

        X, _ = load_iris(return_X_y=True)
        explainer = TabularExplainer()
        result = explainer.global_explain(iris_model, X, feature_names=iris_features)

        json.dumps(result["plot_json"])


def test_contrastive_explain_handles_pipeline_with_string_columns():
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
    model = Pipeline(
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
    model.fit(frame, labels)

    result = TabularExplainer().contrastive_explain(
        model,
        {"size": 2, "color": "red"},
        "large",
        training_data=frame,
        feature_names=["size", "color"],
        class_labels=["large", "small"],
    )

    assert "error" not in result, result.get("error")
    assert result["actual_prediction"] == "small"
    assert {f["feature"] for f in result["opposing_features"] + result["supporting_features"]} == {
        "size",
        "color",
    }
