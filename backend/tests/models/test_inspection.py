import pickle
from pathlib import Path

import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.models.inspection import inspect_model


@pytest.fixture
def iris_classifier(tmp_path: Path) -> Path:
    frame = pd.DataFrame(
        {
            "age": [20, 30, 40, 50, 60, 70],
            "status": ["low", "low", "medium", "medium", "high", "high"],
        }
    )
    target = ["no", "no", "yes", "yes", "yes", "no"]
    model = Pipeline(
        [
            (
                "preprocess",
                ColumnTransformer(
                    [
                        ("numeric", StandardScaler(), ["age"]),
                        ("category", OneHotEncoder(handle_unknown="ignore"), ["status"]),
                    ]
                ),
            ),
            ("classifier", LogisticRegression(max_iter=200)),
        ]
    ).fit(frame, target)
    path = tmp_path / "customer_risk.pkl"
    path.write_bytes(pickle.dumps(model))
    return path


@pytest.fixture
def mnist_scripted_pt() -> Path:
    return (
        Path(__file__).resolve().parents[3]
        / "uploads_temp"
        / "picture_model"
        / "mnist_model_scripted.pt"
    )


def test_inspect_sklearn_pipeline_extracts_labels_algorithm_and_features(iris_classifier):
    inspection = inspect_model(iris_classifier)

    assert inspection.model_type == "classifier"
    assert inspection.framework == "sklearn"
    assert inspection.fields["model_name"].value == "customer_risk"
    assert inspection.fields["algorithm"].value == "LogisticRegression"
    assert inspection.fields["target_classes"].value == ["no", "yes"]
    assert inspection.fields["target_classes"].confidence == "high"
    assert inspection.fields["feature_specs"].value == [
        {"name": "age", "dtype": "float"},
        {"name": "status", "dtype": "category"},
    ]
    assert inspection.fields["description"].value is None
    assert inspection.fields["training_notes"].value is None


def test_inspect_uses_weak_filename_fallback_for_dataset_name(iris_classifier):
    inspection = inspect_model(iris_classifier)

    assert inspection.fields["dataset_name"].value == "customer_risk"
    assert inspection.fields["dataset_name"].confidence == "low"


def test_inspect_torchscript_does_not_fabricate_image_contract(mnist_scripted_pt):
    inspection = inspect_model(mnist_scripted_pt)

    assert inspection.model_type == "classifier"
    assert inspection.framework == "torch"
    assert inspection.modality == "image"
    assert inspection.fields["target_classes"].value is None
    assert inspection.fields["image_preprocessing"].value is None
    assert inspection.fields["description"].value is None
    assert inspection.fields["training_notes"].value is None


def test_inspect_accepts_a_plain_decision_tree(tmp_path: Path):
    model = DecisionTreeClassifier(max_depth=2).fit(
        [[0], [1], [2], [3]], ["negative", "negative", "positive", "positive"]
    )
    path = tmp_path / "tree.pkl"
    path.write_bytes(pickle.dumps(model))

    inspection = inspect_model(path)

    assert inspection.fields["algorithm"].value == "DecisionTreeClassifier"
    assert inspection.fields["target_classes"].value == ["negative", "positive"]
