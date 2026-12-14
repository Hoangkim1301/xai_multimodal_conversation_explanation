import pickle

import pandas as pd
import pytest
import torch
import torch.nn as nn
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from src.agent.tools.performance.tool import get_model_performance
from src.models import loader
from src.models import metadata as meta_module
from src.models.metadata import DatasetMetadata, FeatureSpec, ModelMetadata


class FixedImageClassifier(nn.Module):
    """Classify the two fixture rows from their first normalized pixel."""

    def forward(self, inputs):
        first_pixel = inputs[:, 0, 0, 0]
        logits = torch.zeros((len(inputs), 10), dtype=inputs.dtype)
        logits[:, 1] = torch.where(first_pixel > 0, 10.0, -10.0)
        logits[:, 9] = torch.where(first_pixel <= 0, 10.0, -10.0)
        return logits


class StatefulImageClassifier(nn.Module):
    """Use a stateful inference layer so evaluation mode is observable."""

    def __init__(self):
        super().__init__()
        self.dropout = nn.Dropout(p=0.5)

    def forward(self, inputs):
        first_pixel = self.dropout(inputs[:, 0, 0, 0])
        logits = torch.zeros((len(inputs), 10), dtype=inputs.dtype)
        logits[:, 1] = torch.where(first_pixel > 0, 10.0, -10.0)
        logits[:, 9] = torch.where(first_pixel <= 0, 10.0, -10.0)
        return logits


class OneLogitImageClassifier(nn.Module):
    def forward(self, inputs):
        return torch.zeros((len(inputs), 1), dtype=inputs.dtype)


class WidthMismatchImageClassifier(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width

    def forward(self, inputs):
        return torch.zeros((len(inputs), self.width), dtype=inputs.dtype)


IMAGE_PREPROCESSING = {
    "size": [28, 28],
    "color_mode": "grayscale",
    "normalize_mean": [0.1307],
    "normalize_std": [0.3081],
}


def write_image_training_csv(path):
    pixels = torch.zeros((2, 784), dtype=torch.uint8).numpy()
    pixels[0, 0] = 255
    frame = pd.DataFrame({f"pixel{i}": pixels[:, i] for i in range(784)})
    frame["label"] = [1, 9]
    frame.to_csv(path, index=False)
    return path


@pytest.fixture(autouse=True)
def reset_state():
    loader.clear_registry()
    meta_module.clear()
    yield
    loader.clear_registry()
    meta_module.clear()


@pytest.fixture
def iris_record(tmp_path):
    X, y = load_iris(return_X_y=True)
    clf = DecisionTreeClassifier(max_depth=2).fit(X, y)
    path = tmp_path / "iris.pkl"
    path.write_bytes(pickle.dumps(clf))
    record = loader.load_model(path)
    loader.register(record)
    return record


@pytest.fixture
def iris_metadata(iris_record):
    meta = ModelMetadata(
        name="Iris classifier",
        dataset=DatasetMetadata(
            name="Iris",
            feature_specs=[
                FeatureSpec(name="sepal_length", dtype="float"),
                FeatureSpec(name="sepal_width", dtype="float"),
                FeatureSpec(name="petal_length", dtype="float"),
                FeatureSpec(name="petal_width", dtype="float"),
            ],
            target_classes=["setosa", "versicolor", "virginica"],
        ),
    )
    meta_module.store(iris_record.model_id, meta)
    return meta


@pytest.fixture
def iris_with_training_data(iris_record, tmp_path):
    X, y = load_iris(return_X_y=True)
    df = pd.DataFrame(
        X,
        columns=["sepal_length", "sepal_width", "petal_length", "petal_width"],
    )
    df["target"] = y
    csv_path = tmp_path / "iris_training.csv"
    df.to_csv(csv_path, index=False)
    loader.set_training_data(iris_record.model_id, csv_path)
    return iris_record


def test_performance_returns_all_metrics(iris_with_training_data, iris_metadata):
    result = get_model_performance.invoke({"metric": "all"})
    assert "error" not in result, f"Unexpected error: {result.get('error')}"
    assert "accuracy" in result
    assert "f1_macro" in result
    assert "precision_macro" in result
    assert "recall_macro" in result
    assert "n_samples" in result


def test_performance_single_metric(iris_with_training_data, iris_metadata):
    result = get_model_performance.invoke({"metric": "accuracy"})
    assert "error" not in result
    assert "accuracy" in result
    assert "f1_macro" not in result


def _register_named_column_pipeline(tmp_path):
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    df = pd.DataFrame(
        {
            "colour": ["red", "blue", "red", "blue", "red", "blue"],
            "size": [1.0, 2.0, 1.5, 2.5, 1.2, 2.2],
            "target": ["a", "b", "a", "b", "a", "b"],
        }
    )
    model = Pipeline(
        [
            (
                "prep",
                ColumnTransformer([("cat", OneHotEncoder(), ["colour"])], remainder="passthrough"),
            ),
            ("clf", DecisionTreeClassifier(random_state=0)),
        ]
    ).fit(df[["colour", "size"]], df["target"])
    path = tmp_path / "named.pkl"
    path.write_bytes(pickle.dumps(model))
    record = loader.load_model(path)
    loader.register(record)
    csv_path = tmp_path / "named.csv"
    df.to_csv(csv_path, index=False)
    loader.set_training_data(record.model_id, csv_path)
    meta_module.store(
        record.model_id,
        ModelMetadata(
            name="Named columns",
            dataset=DatasetMetadata(
                name="named",
                feature_specs=[
                    FeatureSpec(name="colour", dtype="category"),
                    FeatureSpec(name="size", dtype="float"),
                ],
                target_classes=["a", "b"],
            ),
        ),
    )
    return record


def test_performance_keeps_column_names_for_pipelines(tmp_path):
    _register_named_column_pipeline(tmp_path)
    result = get_model_performance.invoke({"metric": "accuracy"})
    assert "error" not in result, result
    assert result["accuracy"] == 1.0


def test_performance_returns_error_instead_of_raising(tmp_path, monkeypatch):
    _register_named_column_pipeline(tmp_path)

    def boom(*_args, **_kwargs):
        raise ValueError("model cannot score this data")

    monkeypatch.setattr("src.xai.performance.compute_performance", boom)
    result = get_model_performance.invoke({"metric": "accuracy"})
    assert "model cannot score this data" in result["error"]


def test_performance_no_training_data_returns_error(iris_record, iris_metadata):
    result = get_model_performance.invoke({"metric": "all"})
    assert "error" in result
    assert "training data" in result["error"].lower()


def test_performance_no_model_returns_error():
    result = get_model_performance.invoke({"metric": "all"})
    assert "error" in result
    assert "upload" in result["error"].lower()


def test_image_performance_evaluates_callable_model(iris_record, iris_metadata, tmp_path):
    iris_record.model = FixedImageClassifier()
    iris_record.model_type = "classifier"
    iris_record.framework = "torch"
    iris_record.modality = "image"
    iris_record.preprocessing = IMAGE_PREPROCESSING
    iris_record.classes = [str(i) for i in range(10)]
    csv_path = write_image_training_csv(tmp_path / "image_training.csv")
    loader.set_training_data(iris_record.model_id, csv_path)

    result = get_model_performance.invoke({"model_id": iris_record.model_id, "metric": "accuracy"})

    assert "error" not in result
    assert result["accuracy"] == pytest.approx(1.0)
    assert result["n_samples"] == 2


def test_image_performance_sets_eval_mode(iris_record, iris_metadata, tmp_path):
    model = StatefulImageClassifier().train()
    iris_record.model = model
    iris_record.model_type = "classifier"
    iris_record.framework = "torch"
    iris_record.modality = "image"
    iris_record.preprocessing = IMAGE_PREPROCESSING
    iris_record.classes = [str(i) for i in range(10)]
    csv_path = write_image_training_csv(tmp_path / "image_training.csv")
    loader.set_training_data(iris_record.model_id, csv_path)

    result = get_model_performance.invoke({"model_id": iris_record.model_id, "metric": "accuracy"})
    second_result = get_model_performance.invoke(
        {"model_id": iris_record.model_id, "metric": "accuracy"}
    )

    assert "error" not in result
    assert model.training is True
    assert second_result["accuracy"] == result["accuracy"]


def _configure_image_performance_record(record, model, tmp_path):
    record.model = model
    record.model_type = "classifier"
    record.framework = "torch"
    record.modality = "image"
    record.preprocessing = IMAGE_PREPROCESSING
    record.classes = [str(i) for i in range(10)]
    loader.set_training_data(
        record.model_id, write_image_training_csv(tmp_path / "image_training.csv")
    )


def test_image_performance_rejects_one_logit_output(iris_record, iris_metadata, tmp_path):
    _configure_image_performance_record(iris_record, OneLogitImageClassifier(), tmp_path)

    result = get_model_performance.invoke({"model_id": iris_record.model_id, "metric": "accuracy"})

    assert "error" in result
    assert "at least two" in result["error"].lower()


@pytest.mark.parametrize("width", [3, 12])
def test_image_performance_rejects_class_width_mismatch(
    iris_record, iris_metadata, tmp_path, width
):
    _configure_image_performance_record(iris_record, WidthMismatchImageClassifier(width), tmp_path)

    result = get_model_performance.invoke({"model_id": iris_record.model_id, "metric": "accuracy"})

    assert "error" in result
    assert "class" in result["error"].lower()


def test_performance_reports_missing_feature_columns_instead_of_raising(
    iris_record, iris_metadata, tmp_path
):
    csv_path = tmp_path / "renamed.csv"
    pd.DataFrame(
        {"a": [1.0, 2.0], "b": [1.0, 2.0], "c": [1.0, 2.0], "d": [1.0, 2.0], "target": [0, 1]}
    ).to_csv(csv_path, index=False)
    loader.set_training_data(iris_record.model_id, csv_path)

    result = get_model_performance.invoke({"metric": "accuracy"})

    assert "error" in result
    assert "sepal_length" in result["error"]
    assert "petal_width" in result["error"]


def test_performance_refuses_to_use_a_feature_as_the_target(iris_record, iris_metadata, tmp_path):
    # Integer-valued features would otherwise score as a valid label column.
    csv_path = tmp_path / "features_only.csv"
    pd.DataFrame(
        {
            "sepal_length": [1, 2, 0, 1, 2, 0],
            "sepal_width": [1, 0, 2, 1, 0, 2],
            "petal_length": [0, 1, 2, 0, 1, 2],
            "petal_width": [2, 1, 0, 2, 1, 0],
        }
    ).to_csv(csv_path, index=False)
    loader.set_training_data(iris_record.model_id, csv_path)

    result = get_model_performance.invoke({"metric": "accuracy"})

    assert "error" in result
    assert "target" in result["error"].lower()
    assert "accuracy" not in result
