"""The LLM-facing schema of every tool: what ``bind_tools`` actually sends to the model."""

import pytest
from langchain_core.utils.function_calling import convert_to_openai_tool
from src.agent.tools.registry import discover_tools

MODEL_ID_DESCRIPTION = "model_id from the model catalog; omit when only one model exists."
METRICS = ["accuracy", "f1", "precision", "recall", "roc_auc", "all"]

TOOLS_BY_NAME = {t.name: t for t in discover_tools(disabled=())}


def llm_schema(name: str) -> dict:
    """Return the function definition the model sees for a tool."""
    return convert_to_openai_tool(TOOLS_BY_NAME[name])["function"]


@pytest.fixture(params=sorted(TOOLS_BY_NAME))
def schema(request) -> dict:
    return llm_schema(request.param)


def test_description_has_no_docstring_sections(schema):
    description = schema["description"]

    assert "Returns:" not in description
    assert "Args:" not in description


def test_description_states_when_to_use_the_tool(schema):
    assert "Use when" in schema["description"]


def test_every_argument_has_a_description(schema):
    properties = schema["parameters"]["properties"]

    missing = [name for name, spec in properties.items() if not spec.get("description")]
    assert missing == []


def test_model_id_description_is_uniform(schema):
    model_id = schema["parameters"]["properties"]["model_id"]

    assert model_id["description"] == MODEL_ID_DESCRIPTION


def test_metric_is_an_enum_defaulting_to_all():
    metric = llm_schema("get_model_performance")["parameters"]["properties"]["metric"]

    assert metric["enum"] == METRICS
    assert metric["default"] == "all"
    assert "required" not in llm_schema("get_model_performance")["parameters"]


def test_metric_values_are_each_computed_by_the_performance_module():
    import numpy as np
    from src.xai.performance import compute_performance_from_predictions

    y = np.array([0, 1, 0, 1])
    proba = np.array([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0.4, 0.6]])
    for metric in METRICS:
        if metric == "all":
            continue
        result = compute_performance_from_predictions(y, y, y_proba=proba, metric=metric)
        computed = {key for key in result if key not in {"metric", "n_samples"}}
        assert computed, f"{metric} produced no metric value"
        assert all(key.startswith(metric) for key in computed), (metric, computed)


def test_instance_argument_explains_each_modality():
    for name in (
        "get_prediction",
        "get_local_explanation",
        "explain_why_not",
        "explain_how_to_be_that",
    ):
        text = llm_schema(name)["parameters"]["properties"]["instance"]["description"]
        assert "feature name" in text
        assert '"text"' in text
        assert "{}" in text and "chat attachment" in text, name


def test_instance_argument_marks_image_models_unsupported_where_they_are():
    for name in ("explain_how_to_still_be_this", "get_llm_opinion"):
        text = llm_schema(name)["parameters"]["properties"]["instance"]["description"]
        assert "Image models are not supported" in text, name


def test_label_arguments_point_to_the_catalog_classes():
    for name, argument in [
        ("explain_why_not", "expected_label"),
        ("explain_how_to_be_that", "target_label"),
        ("get_local_explanation", "prediction_label"),
    ]:
        text = llm_schema(name)["parameters"]["properties"][argument]["description"]
        assert "class label from the model catalog" in " ".join(text.split()), name


def test_required_arguments_are_unchanged():
    required = {
        name: sorted(llm_schema(name)["parameters"].get("required", [])) for name in TOOLS_BY_NAME
    }

    assert required == {
        "explain_how_to_be_that": ["instance", "target_label"],
        "explain_how_to_still_be_this": ["instance"],
        "explain_why_not": ["expected_label", "instance"],
        "get_data_information": [],
        "get_global_explanation": [],
        "get_llm_opinion": ["instance"],
        "get_local_explanation": ["instance"],
        "get_model_information": [],
        "get_model_performance": [],
        "get_output_information": [],
        "get_prediction": ["instance"],
    }


def test_invalid_metric_is_rejected_by_the_schema():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        TOOLS_BY_NAME["get_model_performance"].tool_call_schema.model_validate(
            {"metric": "f1_macro"}
        )
