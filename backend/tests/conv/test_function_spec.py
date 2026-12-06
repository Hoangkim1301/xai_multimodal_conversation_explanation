"""Unit tests for src.conv.function_spec."""

from src.conv.function_spec import FUNCTION_SPECS, FunctionSpec


class TestFunctionSpecs:
    def test_all_specs_present(self):
        assert len(FUNCTION_SPECS) == 11

    def test_get_prediction_has_instance_required(self):
        spec = FUNCTION_SPECS.get("get_prediction")
        assert spec is not None
        assert "instance" in [a.name for a in spec.args]
        instance_arg = next(a for a in spec.args if a.name == "instance")
        assert instance_arg.required is True

    def test_get_llm_opinion_has_instance_required(self):
        spec = FUNCTION_SPECS.get("get_llm_opinion")
        assert spec is not None
        assert "instance" in [a.name for a in spec.args]
        instance_arg = next(a for a in spec.args if a.name == "instance")
        assert instance_arg.required is True

    def test_no_param_functions_have_empty_required(self):
        for name in [
            "get_model_information",
            "get_data_information",
            "get_output_information",
            "get_global_explanation",
        ]:
            spec = FUNCTION_SPECS.get(name)
            assert spec is not None, f"Missing spec: {name}"
            required = [a.name for a in spec.args if a.required]
            assert required == [], f"{name} should have no required args, got {required}"

    def test_get_local_explanation_instance_required_label_optional(self):
        spec = FUNCTION_SPECS.get("get_local_explanation")
        assert spec is not None
        names_required = [a.name for a in spec.args if a.required]
        names_optional = [a.name for a in spec.args if not a.required]
        assert "instance" in names_required
        assert "prediction_label" in names_optional

    def test_explain_why_not_has_both_required(self):
        spec = FUNCTION_SPECS.get("explain_why_not")
        assert spec is not None
        required = [a.name for a in spec.args if a.required]
        assert "instance" in required
        assert "expected_label" in required

    def test_explain_how_to_be_that_has_both_required(self):
        spec = FUNCTION_SPECS.get("explain_how_to_be_that")
        assert spec is not None
        required = [a.name for a in spec.args if a.required]
        assert "instance" in required
        assert "target_label" in required

    def test_all_specs_instantiate(self):
        for name, spec in FUNCTION_SPECS.items():
            assert isinstance(spec, FunctionSpec)
            assert spec.name == name
            assert len(spec.description) > 0

    def test_get_spec_returns_none_for_unknown(self):
        assert FUNCTION_SPECS.get("nonexistent_function") is None
