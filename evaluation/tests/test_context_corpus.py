from __future__ import annotations

from pathlib import Path

from simxai_eval.cli import load_named_suite
from simxai_eval.schema_io import load_scenario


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
    assert len(scenario_ids) == 13
