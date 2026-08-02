from __future__ import annotations

from collections import Counter
from pathlib import Path

from simxai_eval.schema_io import load_scenario, load_suite


ROOT = Path("evaluation/scenarios")
ALL_ELEVEN_XAI_TOOLS = {
    "get_prediction",
    "get_global_explanation",
    "get_local_explanation",
    "explain_why_not",
    "explain_how_to_be_that",
    "explain_how_to_still_be_this",
    "explain_what_if",
    "get_model_performance",
    "get_data_information",
    "get_model_information",
    "get_output_information",
}


def _load_named_suite(name: str):
    manifest = load_suite(ROOT / "suites" / f"{name}.yaml")
    scenarios = [load_scenario(ROOT / "cases" / f"{case_id}.yaml") for case_id in manifest.scenario_ids]
    assert all(scenario.suite == "smoke" for scenario in scenarios)
    return manifest, scenarios


def test_smoke_suite_has_balanced_complete_coverage() -> None:
    manifest, scenarios = _load_named_suite("smoke")

    assert len(scenarios) == 20
    assert Counter(s.difficulty.value for s in scenarios) == {
        "basic": 4,
        "standard": 8,
        "complex": 5,
        "adversarial": 3,
    }
    covered_tools = {
        call.name
        for scenario in scenarios
        for call in scenario.oracle.trajectory.required_calls
    }
    assert covered_tools == ALL_ELEVEN_XAI_TOOLS
    assert {modality for s in scenarios for modality in s.modalities} == {
        "tabular",
        "text",
        "image",
    }
    assert manifest.required_difficulty_counts == Counter(s.difficulty for s in scenarios)


def test_every_case_declares_agent_executable_oracles_and_budgets() -> None:
    _, scenarios = _load_named_suite("smoke")

    for scenario in scenarios:
        aliases = {fixture.alias for fixture in scenario.setup.models}
        for call in scenario.oracle.trajectory.required_calls:
            if call.selected_model_id is not None:
                assert call.selected_model_id in aliases
        assert scenario.oracle.response.forbidden_claim_types
        assert scenario.oracle.hard_failures
        assert scenario.budgets.max_tool_calls is not None
        assert scenario.budgets.timeout_seconds <= 180


def test_nightly_and_release_manifests_reference_only_smoke_cases() -> None:
    smoke, _ = _load_named_suite("smoke")
    known = set(smoke.scenario_ids)

    for name in ("nightly", "release"):
        manifest = load_suite(ROOT / "suites" / f"{name}.yaml")
        assert set(manifest.scenario_ids) <= known
        assert manifest.scenario_ids


def test_image_cases_use_the_uploaded_mnist_model_and_digit_inputs() -> None:
    _, scenarios = _load_named_suite("smoke")
    image_cases = [scenario for scenario in scenarios if "image" in scenario.modalities]

    model_names = {
        fixture.catalog_name
        for scenario in image_cases
        for fixture in scenario.setup.models
    }
    assert model_names == {"mnist_model_scripted"}
    image_paths = {
        attachment.path
        for scenario in image_cases
        for attachment in scenario.setup.attachments
    }
    assert image_paths <= {
        "evaluation/fixtures/images/mnist-digit-1.png",
        "evaluation/fixtures/images/mnist-digit-9.png",
    }
    assert image_paths


def test_smoke_cases_reference_models_from_the_live_upload_catalog() -> None:
    _, scenarios = _load_named_suite("smoke")

    catalog_names = {
        fixture.catalog_name
        for scenario in scenarios
        for fixture in scenario.setup.models
    }

    assert catalog_names <= {
        "heart-risk",
        "diabetes_model",
        "sentiment",
        "mnist_model_scripted",
    }


def test_image_prediction_does_not_require_internal_instance_argument_shape() -> None:
    scenario = load_scenario(
        ROOT / "cases" / "standard-image-prediction-011.yaml"
    )

    prediction = scenario.oracle.trajectory.required_calls[0]
    assert prediction.name == "get_prediction"
    assert prediction.arguments == []
