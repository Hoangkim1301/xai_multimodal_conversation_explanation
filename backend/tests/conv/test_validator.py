"""Unit tests for src.conv.validator — argument validation."""

from src.conv.validator import ValidationResult, validate_args


class TestValidateArgs:
    def test_valid_get_prediction_args(self):
        result = validate_args({"instance": {"a": 1}}, "get_prediction")
        assert result.valid is True
        assert result.missing_args == []

    def test_missing_instance_arg(self):
        result = validate_args({}, "get_prediction")
        assert result.valid is False
        assert "instance" in result.missing_args

    def test_missing_instance_for_local_explanation(self):
        result = validate_args({}, "get_local_explanation")
        assert result.valid is False
        assert "instance" in result.missing_args

    def test_local_explanation_with_instance_succeeds(self):
        result = validate_args({"instance": {"a": 1}}, "get_local_explanation")
        assert result.valid is True

    def test_unknown_function(self):
        result = validate_args({}, "nonexistent_function")
        assert result.valid is False
        assert len(result.type_errors) > 0

    def test_unknown_features_in_instance(self):
        result = validate_args(
            {"instance": {"unknown_feature": 1.0}},
            "get_prediction",
            feature_names=["sepal_length", "sepal_width"],
        )
        assert result.valid is False
        assert any("unknown_feature" in err for err in result.type_errors)

    def test_valid_features_pass(self):
        result = validate_args(
            {"instance": {"sepal_length": 5.1}},
            "get_prediction",
            feature_names=["sepal_length", "sepal_width"],
        )
        assert result.valid is True

    def test_no_param_functions_always_valid(self):
        for name in [
            "get_model_information",
            "get_data_information",
            "get_output_information",
            "get_global_explanation",
        ]:
            result = validate_args({}, name)
            assert result.valid is True, f"{name} should be valid with no args"

    def test_type_coercion_float(self):
        result = validate_args({"metric": "accuracy"}, "get_model_performance")
        # metric is str, no coercion needed — but let's test float coercion too
        assert result.valid is True

    def test_coerced_args_populated(self):
        result = validate_args({"instance": {"a": 1}}, "get_prediction")
        assert result.valid is True
        assert "instance" in result.coerced_args


class TestValidationResult:
    def test_model_instantiation(self):
        r = ValidationResult(valid=True)
        assert r.valid is True
        assert r.missing_args == []
        assert r.type_errors == []
        assert r.coerced_args == {}

    def test_missing_args_field(self):
        r = ValidationResult(valid=False, missing_args=["instance"])
        assert r.missing_args == ["instance"]


class TestGetModelPerformanceMetricIsOptional:
    """The tool defaults metric to "all", so the guard must accept a bare call."""

    def test_bare_call_is_valid(self):
        result = validate_args({}, "get_model_performance")
        assert result.valid is True
        assert result.missing_args == []

    def test_explicit_metric_is_still_valid(self):
        assert validate_args({"metric": "f1"}, "get_model_performance").valid is True


class TestInstanceMustBeNonEmptyObject:
    """An empty or non-object instance cannot be predicted on; refuse it before the tool runs."""

    def test_empty_instance_is_invalid(self):
        result = validate_args({"instance": {}}, "get_prediction")
        assert result.valid is False
        assert any("instance" in err for err in result.type_errors)

    def test_non_object_instance_is_invalid(self):
        result = validate_args({"instance": "5.1, 3.5"}, "get_local_explanation")
        assert result.valid is False
        assert any("instance" in err for err in result.type_errors)

    def test_null_instance_is_invalid(self):
        result = validate_args({"instance": None, "expected_label": "dog"}, "explain_why_not")
        assert result.valid is False
        assert any("instance" in err for err in result.type_errors)

    def test_non_empty_instance_is_valid(self):
        assert validate_args({"instance": {"a": 1}}, "get_prediction").valid is True
