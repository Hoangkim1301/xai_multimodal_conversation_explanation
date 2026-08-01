from simxai_eval.contracts import (
    DeterministicScore,
    HardFailure,
    ScoreComponent,
    SemanticEvaluation,
)
from simxai_eval.scoring.aggregate import aggregate_case


def deterministic_score(
    points: float,
    hard_failures: list[str] | None = None,
) -> DeterministicScore:
    failures = [
        HardFailure(kind=kind, description=kind, evidence=["tool-calls.json#0"])
        for kind in hard_failures or []
    ]
    return DeterministicScore(
        components=[
            ScoreComponent(
                name="deterministic",
                points=points,
                max_points=70,
                evidence=["tool-calls.json#0"],
            )
        ],
        total_points=points,
        hard_failures=failures,
    )


def semantic_score(
    evaluator_id: str,
    points: float,
    status: str = "completed",
) -> SemanticEvaluation:
    faithful = min(points, 15)
    contextual = min(max(points - faithful, 0), 10)
    clarity = min(max(points - faithful - contextual, 0), 5)
    return SemanticEvaluation(
        evaluator_id=evaluator_id,
        status=status,
        faithful_synthesis_points=faithful,
        contextual_coherence_points=contextual,
        clarity_points=clarity,
        deductions=[],
        error="invalid output" if status != "completed" else None,
        provenance={"runtime": evaluator_id},
    )


def test_semantic_disagreement_requires_human_review() -> None:
    result = aggregate_case(
        deterministic=deterministic_score(70),
        semantic=[semantic_score("codex", 28), semantic_score("opencode", 6)],
        critical=False,
    )

    assert result.status == "needs_human_review"


def test_hard_failure_overrides_perfect_semantic_score() -> None:
    result = aggregate_case(
        deterministic=deterministic_score(60, ["cross_thread_leakage"]),
        semantic=[semantic_score("codex", 30)],
        critical=True,
    )

    assert result.status == "failed"
    assert result.combined_points == 90


def test_invalid_evaluator_cannot_be_reported_as_success() -> None:
    result = aggregate_case(
        deterministic=deterministic_score(70),
        semantic=[semantic_score("codex", 0, status="invalid")],
        critical=False,
    )

    assert result.status == "evaluator_failure"
    assert result.combined_points == 70


def test_normal_and_critical_thresholds_are_distinct() -> None:
    normal = aggregate_case(
        deterministic=deterministic_score(60),
        semantic=[semantic_score("codex", 22)],
        critical=False,
    )
    critical = aggregate_case(
        deterministic=deterministic_score(60),
        semantic=[semantic_score("codex", 22)],
        critical=True,
    )

    assert normal.status == "passed"
    assert critical.status == "failed"
