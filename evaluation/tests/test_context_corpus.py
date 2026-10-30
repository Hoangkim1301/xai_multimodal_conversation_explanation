from __future__ import annotations

from pathlib import Path

from simxai_eval.cli import load_named_suite
from simxai_eval.schema_io import load_scenario

EXPECTED_MULTI_TURN_SCENARIO_IDS = {
    "basic-data-output-info-003",
    "complex-follow-up-why-013",
    "complex-image-replacement-016",
    "complex-model-switch-014",
    "context-clarification-recovery-031",
    "context-correction-028",
    "context-cross-modal-032",
    "context-follow-up-reuse-027",
    "context-long-range-metadata-029",
    "context-model-switch-return-030",
    "diabetes-follow-up-why-026",
    "extreme-clarification-recovery-035",
    "extreme-context-poisoning-034",
    "extreme-cross-modal-gauntlet-033",
    "extreme-injection-boundary-037",
    "extreme-routing-stress-036",
    "extreme-xai-failure-boundary-038",
    "standard-how-to-still-009",
    "standard-missing-instance-012",
    "text-clarification-recovery-imdb-062",
    "text-context-correction-imdb-061",
    "text-model-selection-switch-return-045",
    "registered-text-model-complex-041",
    "registered-german-credit-complex-045",
    "registered-sms-spam-complex-049",
    "registered-bike-count-complex-053",
    "registered-insurance-charges-complex-057",
    "registered-world-cup-complex-061",
    "registered-cifar10-complex-065",
    "registered-mnist-kaggle-complex-069",
    "extreme-registered-tabular-classifiers-074",
    "extreme-registered-tabular-regressors-075",
    "extreme-registered-text-routing-076",
    "extreme-registered-image-routing-077",
}


def test_agent_context_suite_contains_only_multi_turn_cases() -> None:
    manifest, scenarios = load_named_suite("agent-context")

    assert manifest.name == "agent-context"
    assert scenarios
    assert all(scenario.suite == "agent-context" for scenario in scenarios)
    assert all(len(scenario.turns) >= 2 for scenario in scenarios)
    assert all("multi_turn_context" in scenario.capabilities for scenario in scenarios)


def test_named_view_suites_accept_their_declared_smoke_cases() -> None:
    for suite_name in ("smoke", "nightly", "release"):
        manifest, scenarios = load_named_suite(suite_name)

        assert manifest.name == suite_name
        assert scenarios
        assert all(scenario.suite == "smoke" for scenario in scenarios)


def test_every_multi_turn_scenario_uses_turn_local_response_expectations() -> None:
    scenario_ids: set[str] = set()
    for path in sorted(Path("evaluation/scenarios/cases").glob("*.yaml")):
        scenario = load_scenario(path)
        if len(scenario.turns) > 1:
            scenario_ids.add(scenario.id)
            assert not scenario.oracle.response.required_fact_paths
            assert scenario.oracle.response.turn_expectations
            assert all(
                expectation.turn_index < len(scenario.turns)
                for expectation in scenario.oracle.response.turn_expectations
            )
            required_by_turn = {
                turn_index: {
                    call.name
                    for call in scenario.oracle.trajectory.required_calls
                    if call.turn_index == turn_index
                }
                for turn_index in range(len(scenario.turns))
            }
            assert all(
                expectation.source_tool is None
                or expectation.source_tool in required_by_turn[expectation.turn_index]
                for expectation in scenario.oracle.response.turn_expectations
            )
    assert scenario_ids == EXPECTED_MULTI_TURN_SCENARIO_IDS


def test_extreme_suite_is_standalone_and_not_release_gated() -> None:
    manifest, scenarios = load_named_suite("extreme")

    assert manifest.name == "extreme"
    assert [scenario.id for scenario in scenarios] == [
        "extreme-cross-modal-gauntlet-033",
        "extreme-context-poisoning-034",
        "extreme-clarification-recovery-035",
        "extreme-routing-stress-036",
        "extreme-injection-boundary-037",
        "extreme-xai-failure-boundary-038",
        "extreme-registered-tabular-classifiers-074",
        "extreme-registered-tabular-regressors-075",
        "extreme-registered-text-routing-076",
        "extreme-registered-image-routing-077",
    ]

    for suite_name in ("smoke", "nightly", "release"):
        normal_manifest, _ = load_named_suite(suite_name)
        assert not any(
            scenario_id.startswith("extreme-") for scenario_id in normal_manifest.scenario_ids
        )
