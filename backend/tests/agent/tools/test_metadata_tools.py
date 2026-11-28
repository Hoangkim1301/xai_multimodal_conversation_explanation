import pickle

import pytest
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

from src.agent.tools.data_info.tool import get_data_information
from src.agent.tools.model_info.tool import get_model_information
from src.agent.tools.output_info.tool import get_output_information
from src.models import loader
from src.models import metadata as meta_module
from src.models.metadata import DatasetMetadata, FeatureSpec, ModelMetadata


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


def test_model_info_returns_populated_dict(iris_record, iris_metadata):
    result = get_model_information.invoke({})
    assert "error" not in result
    assert result["name"] == "Iris classifier"
    assert result["dataset_name"] == "Iris"
    assert result["framework"] == "sklearn"
    assert result["n_classes"] == 3
    assert isinstance(result["classes"], list)
    assert result["feature_count"] == 4
    assert [f["name"] for f in result["features"]] == [
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width",
    ]
    assert result["features"][0]["dtype"] == "float"
    assert result["model_id"] == iris_record.model_id


def test_model_info_no_model_returns_error():
    result = get_model_information.invoke({})
    assert "error" in result
    assert "upload" in result["error"].lower()


def test_model_info_no_metadata_returns_defaults(iris_record):
    result = get_model_information.invoke({})
    assert "error" not in result
    assert result["name"] == "Unknown"
    assert result["algorithm"] == "sklearn"
    assert result["description"] == ""
    assert result["training_notes"] == ""


def test_data_info_returns_feature_specs(iris_record, iris_metadata):
    result = get_data_information.invoke({})
    assert "error" not in result
    assert result["dataset_name"] == "Iris"
    features = result["features"]
    assert len(features) == 4
    assert features[0]["name"] == "sepal_length"
    assert features[0]["dtype"] == "float"
    assert result["target_classes"] == ["setosa", "versicolor", "virginica"]
    assert result["training_data_available"] is False


def test_data_info_no_model_returns_error():
    result = get_data_information.invoke({})
    assert "error" in result
    assert "upload" in result["error"].lower()


def test_data_info_no_metadata_returns_error(iris_record):
    result = get_data_information.invoke({})
    assert "error" in result
    assert "metadata" in result["error"].lower()


def test_data_info_refreshes_metadata_from_disk(iris_record, iris_metadata, tmp_path, monkeypatch):
    monkeypatch.setattr("src.config.settings.settings.upload_dir", str(tmp_path))
    loader.save_registry(tmp_path)
    meta_module.clear()
    monkeypatch.setattr(loader, "_DISK_SYNC_ENABLED", True)

    result = get_data_information.invoke({})
    assert "error" not in result
    assert result["dataset_name"] == "Iris"
    assert len(result["features"]) == 4


def test_output_info_returns_model_type_and_classes(iris_record, iris_metadata):
    result = get_output_information.invoke({})
    assert "error" not in result
    assert result["model_type"] == "classifier"
    assert isinstance(result["classes"], list)
    assert len(result["classes"]) == 3
    assert result["has_probabilities"] is True


def test_output_info_no_model_returns_error():
    result = get_output_information.invoke({})
    assert "error" in result
    assert "upload" in result["error"].lower()


def test_output_info_no_metadata_returns_fallback_description(iris_record):
    result = get_output_information.invoke({})
    assert "error" not in result
    assert result["output_description"] == "Model output classes"
