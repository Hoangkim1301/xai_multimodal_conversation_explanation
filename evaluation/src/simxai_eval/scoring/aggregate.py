from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from statistics import mean

from simxai_eval.contracts import (
    CaseStatus,
    DeterministicScore,
    FinalCaseResult,
    RunSummary,
    Scenario,
    SemanticEvaluation,
)


NORMAL_PASS_POINTS = 80.0
CRITICAL_PASS_POINTS = 90.0
SEMANTIC_PASS_POINTS = 21.0
SEMANTIC_DISAGREEMENT_POINTS = 6.0


def _semantic_disagreement(evaluations: list[SemanticEvaluation]) -> bool:
    if len(evaluations) < 2:
        return False
    points = [evaluation.total_points for evaluation in evaluations]
    pass_states = {point >= SEMANTIC_PASS_POINTS for point in points}
    return len(pass_states) > 1 or max(points) - min(points) > SEMANTIC_DISAGREEMENT_POINTS


def aggregate_case(
    *,
    deterministic: DeterministicScore,
    semantic: list[SemanticEvaluation],
    critical: bool,
    scenario_id: str = "case-1",
    repetition: int = 1,
) -> FinalCaseResult:
    completed = [item for item in semantic if item.status == "completed"]
    evaluator_failure = not semantic or len(completed) != len(semantic)
    semantic_points = mean(item.total_points for item in completed) if completed else 0.0
    combined = deterministic.total_points + semantic_points
    threshold = CRITICAL_PASS_POINTS if critical else NORMAL_PASS_POINTS

    if deterministic.hard_failures:
        status = CaseStatus.FAILED
    elif evaluator_failure:
        status = CaseStatus.EVALUATOR_FAILURE
    elif _semantic_disagreement(completed):
        status = CaseStatus.NEEDS_HUMAN_REVIEW
    elif combined >= threshold:
        status = CaseStatus.PASSED
    else:
        status = CaseStatus.FAILED

    evidence = [
        reference
        for component in deterministic.components
        for reference in component.evidence
    ]
    evidence.extend(
        reference
        for failure in deterministic.hard_failures
        for reference in failure.evidence
    )
    evidence.extend(
        reference
        for evaluation in semantic
        for deduction in evaluation.deductions
        for reference in deduction.evidence
    )
    return FinalCaseResult(
        scenario_id=scenario_id,
        repetition=repetition,
        status=status,
        deterministic=deterministic,
        semantic=semantic,
        combined_points=combined,
        evidence=list(dict.fromkeys(evidence)),
    )


def _run_status(cases: list[FinalCaseResult]) -> CaseStatus:
    statuses = {case.status for case in cases}
    for status in (
        CaseStatus.FAILED,
        CaseStatus.EVALUATOR_FAILURE,
        CaseStatus.NEEDS_HUMAN_REVIEW,
    ):
        if status in statuses:
            return status
    return CaseStatus.PASSED if cases else CaseStatus.SKIPPED


def _average_scores(values: Mapping[str, list[float]]) -> dict[str, float]:
    return {name: round(mean(scores), 4) for name, scores in sorted(values.items())}


def aggregate_run(
    run_id: str,
    suite: str,
    cases: list[FinalCaseResult],
    scenarios: Mapping[str, Scenario],
) -> RunSummary:
    capability_values: dict[str, list[float]] = defaultdict(list)
    modality_values: dict[str, list[float]] = defaultdict(list)
    difficulty_counts = defaultdict(int)
    repetitions: dict[str, list[FinalCaseResult]] = defaultdict(list)
    for case in cases:
        scenario = scenarios[case.scenario_id]
        difficulty_counts[scenario.difficulty] += 1
        repetitions[case.scenario_id].append(case)
        for capability in scenario.capabilities:
            capability_values[capability].append(case.combined_points)
        for modality in scenario.modalities:
            modality_values[modality].append(case.combined_points)

    first_pass = 0
    any_pass = 0
    all_pass = 0
    for scenario_cases in repetitions.values():
        ordered = sorted(scenario_cases, key=lambda item: item.repetition)
        passes = [item.status is CaseStatus.PASSED for item in ordered]
        first_pass += int(bool(passes and passes[0]))
        any_pass += int(any(passes))
        all_pass += int(bool(passes) and all(passes))
    scenario_count = len(repetitions)
    denominator = scenario_count or 1
    harness_health = {
        "case_count": len(cases),
        "scenario_count": scenario_count,
        "first_pass_rate": first_pass / denominator,
        "any_pass_rate": any_pass / denominator,
        "all_pass_rate": all_pass / denominator,
        "status_counts": {
            status.value: sum(case.status is status for case in cases)
            for status in CaseStatus
        },
    }
    return RunSummary(
        schema_version=1,
        run_id=run_id,
        suite=suite,
        status=_run_status(cases),
        cases=cases,
        difficulty_counts=dict(difficulty_counts),
        capability_scores=_average_scores(capability_values),
        modality_scores=_average_scores(modality_values),
        harness_health=harness_health,
    )
