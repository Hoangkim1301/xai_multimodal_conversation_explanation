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
