import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier
from src.agent.tools.prediction.inputs import (
    coerce_tabular_instance,
    normalize_tabular_instance,
)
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


def _register_model(tmp_path, model, name="model.pkl"):
    path = tmp_path / name
    path.write_bytes(pickle.dumps(model))
    record = loader.load_model(path)
    loader.register(record)
    return record


def _frame_model(tmp_path, columns):
    """Tiny real model fitted on a DataFrame, so feature_names_in_ is set."""
    X = pd.DataFrame({col: [0.0, 1.0, 2.0, 3.0] for col in columns})
    y = [0, 0, 1, 1]
    return _register_model(tmp_path, DecisionTreeClassifier(max_depth=2).fit(X, y))


def _numpy_model(tmp_path, n_features):
    """Tiny real model fitted on a numpy array, so no feature names are recorded."""
    X = np.array([[0.0] * n_features, [1.0] * n_features, [2.0] * n_features, [3.0] * n_features])
    y = [0, 0, 1, 1]
    return _register_model(tmp_path, DecisionTreeClassifier(max_depth=2).fit(X, y))


def _store_specs(record, specs):
    meta = ModelMetadata(
        name="Toy model",
        dataset=DatasetMetadata(
            name="Toy",
            feature_specs=[FeatureSpec(name=name, dtype=dtype) for name, dtype in specs],
        ),
    )
    meta_module.store(record.model_id, meta)


# Bug A(a): declared feature names must survive label-column dropping.


def test_normalize_keeps_declared_feature_named_class(tmp_path):
    record = _frame_model(tmp_path, ["class", "x"])
    _store_specs(record, [("class", "float"), ("x", "float")])

    result = normalize_tabular_instance({"class": 1.0, "x": 2.0}, record)

    assert result == {"class": 1.0, "x": 2.0}


def test_normalize_keeps_declared_feature_named_y(tmp_path):
    record = _frame_model(tmp_path, ["y", "x"])
    _store_specs(record, [("y", "float"), ("x", "float")])

    result = normalize_tabular_instance({"y": 1.0, "x": 2.0, "label": 0}, record)

    assert result == {"y": 1.0, "x": 2.0}


def test_normalize_with_metadata_still_drops_undeclared_label_column(tmp_path):
    record = _frame_model(tmp_path, ["x"])
    _store_specs(record, [("x", "float")])

    result = normalize_tabular_instance({"x": 1.0, "target": 0}, record)

    assert result == {"x": 1.0}


def test_normalize_without_metadata_keeps_label_named_feature_from_model(tmp_path):
    record = _frame_model(tmp_path, ["class", "x"])

    result = normalize_tabular_instance({"class": 1.0, "x": 2.0}, record)

    assert result == {"class": 1.0, "x": 2.0}


def test_normalize_without_metadata_drops_label_column_not_in_model(tmp_path):
    record = _frame_model(tmp_path, ["a", "b"])

    result = normalize_tabular_instance({"a": 1.0, "b": 2.0, "label": 0}, record)

    assert result == {"a": 1.0, "b": 2.0}


# Bug A(b): never silently pick columns by insertion order.


def test_normalize_selects_model_feature_names_not_leading_keys(tmp_path):
    record = _frame_model(tmp_path, ["a", "b"])

    result = normalize_tabular_instance({"id": 9, "a": 1.0, "b": 2.0}, record)

    assert result == {"a": 1.0, "b": 2.0}


def test_normalize_orders_by_model_feature_names(tmp_path):
    record = _frame_model(tmp_path, ["b", "a"])

    result = normalize_tabular_instance({"a": 1.0, "b": 2.0, "id": 9}, record)

    assert list(result.keys()) == ["b", "a"]
    assert result == {"a": 1.0, "b": 2.0}


def test_normalize_numpy_model_does_not_truncate_extra_columns(tmp_path):
    record = _numpy_model(tmp_path, n_features=2)
    instance = {"id": 9, "a": 1.0, "b": 2.0}

    result = normalize_tabular_instance(instance, record)

    assert result == instance


@pytest.mark.filterwarnings("ignore:X has feature names, but")
def test_prediction_numpy_model_with_extra_column_errors_clearly(tmp_path):
    from src.agent.tools.prediction.tool import get_prediction

    _numpy_model(tmp_path, n_features=2)

    result = get_prediction.invoke({"instance": {"id": 9, "a": 1.0, "b": 2.0}})

    assert "error" in result
    assert "features" in result["error"].lower()
    assert "predicted_label" not in result


# Bug B: int features must not crash on overflow or silently truncate.


@pytest.fixture
def int_metadata_record(tmp_path):
    record = _frame_model(tmp_path, ["n"])
    _store_specs(record, [("n", "int")])
    return record


@pytest.mark.parametrize("raw", ["inf", "-inf", "1e400", "-1e400"])
def test_coerce_int_keeps_non_finite_strings(int_metadata_record, raw):
    result = coerce_tabular_instance({"n": raw}, int_metadata_record)

    assert result == {"n": raw}


@pytest.mark.parametrize("raw", ["3.7", "0.5", "2.0000001"])
def test_coerce_int_keeps_non_integral_strings(int_metadata_record, raw):
    result = coerce_tabular_instance({"n": raw}, int_metadata_record)

    assert result == {"n": raw}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("42", 42), (" 7 ", 7), ("3.0", 3), ("1e3", 1000), ("-2", -2)],
)
def test_coerce_int_converts_integral_strings(int_metadata_record, raw, expected):
    result = coerce_tabular_instance({"n": raw}, int_metadata_record)

    assert result == {"n": expected}
    assert type(result["n"]) is int


def test_coerce_int_keeps_large_integer_exact(int_metadata_record):
    big = "12345678901234567891"

    result = coerce_tabular_instance({"n": big}, int_metadata_record)

    assert result == {"n": 12345678901234567891}
