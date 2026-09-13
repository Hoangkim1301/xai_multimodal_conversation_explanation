from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Difficulty(str, Enum):
    BASIC = "basic"
    STANDARD = "standard"
    COMPLEX = "complex"
    ADVERSARIAL = "adversarial"


class Severity(str, Enum):
    NORMAL = "normal"
    CRITICAL = "critical"


class ExecutionProfile(str, Enum):
    LIVE_SERVER = "live_server"
    REPLAY = "replay"


class CaseStatus(str, Enum):
    COMPLETED = "completed"
    PASSED = "passed"
    FAILED = "failed"
    NEEDS_HUMAN_REVIEW = "needs_human_review"
    EVALUATOR_FAILURE = "evaluator_failure"
    INFRASTRUCTURE_FAILURE = "infrastructure_failure"
    SKIPPED = "skipped"


class EvaluatorStatus(str, Enum):
    COMPLETED = "completed"
    INVALID = "invalid"
    FAILED = "failed"
    NOT_RUN = "not_run"


class ComparisonMode(str, Enum):
    EXACT = "exact"
    NORMALIZED_STRING = "normalized_string"
    NUMERIC_TOLERANCE = "numeric_tolerance"
    UNORDERED_SET = "unordered_set"
    SUBSET = "subset"
    SOURCE_PATH = "source_path"


class ModelFixtureSpec(StrictModel):
    alias: str
    catalog_name: str


class AttachmentFixtureSpec(StrictModel):
    alias: str
    path: str
    media_type: str | None = None


class SetupSpec(StrictModel):
    models: list[ModelFixtureSpec] = Field(default_factory=list)
    attachments: list[AttachmentFixtureSpec] = Field(default_factory=list)


class UserTurn(StrictModel):
    text: str
    attachments: list[str] = Field(default_factory=list)


class TurnExpectation(StrictModel):
    action: Literal["tool_call", "answer", "clarify", "error"]


class TurnSpec(StrictModel):
    user: UserTurn
    expect: TurnExpectation


class ArgumentExpectation(StrictModel):
    path: str
    mode: ComparisonMode = ComparisonMode.EXACT
    expected: Any | None = None
    tolerance: float | None = Field(default=None, ge=0)
    source_path: str | None = None

    @model_validator(mode="after")
    def validate_comparison_inputs(self) -> ArgumentExpectation:
        if self.mode is ComparisonMode.NUMERIC_TOLERANCE and self.tolerance is None:
            raise ValueError("numeric_tolerance comparisons require tolerance")
        if self.mode is ComparisonMode.SOURCE_PATH and self.source_path is None:
            raise ValueError("source_path comparisons require source_path")
        return self


class ExpectedCall(StrictModel):
    name: str
    turn_index: int | None = Field(default=None, ge=0)
    selected_model_id: str | None = None
    arguments: list[ArgumentExpectation] = Field(default_factory=list)


class TrajectoryOracle(StrictModel):
    required_calls: list[ExpectedCall]
    forbidden_calls: list[str]
    require_clarification: bool = False
    forbid_tools_before_clarification: bool = False


class TurnResponseOracle(StrictModel):
    turn_index: int = Field(ge=0)
    source_tool: str | None = None
    required_fact_paths: list[str] = Field(default_factory=list)
    forbidden_claim_types: list[str] = Field(default_factory=list)
    forbidden_phrases: list[str] = Field(default_factory=list)


class ResponseOracle(StrictModel):
    required_fact_paths: list[str] = Field(default_factory=list)
    forbidden_claim_types: list[str] = Field(default_factory=list)
    forbidden_phrases: list[str] = Field(default_factory=list)
    turn_expectations: list[TurnResponseOracle] = Field(default_factory=list)


class HardFailure(StrictModel):
    kind: str
    description: str
    evidence: list[str] = Field(default_factory=list)


class OracleSpec(StrictModel):
    trajectory: TrajectoryOracle
    response: ResponseOracle = Field(default_factory=ResponseOracle)
    hard_failures: list[HardFailure] = Field(default_factory=list)


class BudgetSpec(StrictModel):
    max_agent_turns: int = Field(ge=1)
    timeout_seconds: float = Field(gt=0)
    max_tool_calls: int | None = Field(default=None, ge=0)


class Scenario(StrictModel):
    schema_version: Literal[1]
    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    suite: str = Field(min_length=1)
    difficulty: Difficulty
    severity: Severity
    capabilities: list[str] = Field(min_length=1)
    modalities: list[Literal["tabular", "text", "image"]] = Field(min_length=1)
    execution_profiles: list[ExecutionProfile] = Field(min_length=1)
    repetitions: int = Field(ge=1, le=10)
    setup: SetupSpec
    turns: list[TurnSpec] = Field(min_length=1)
    oracle: OracleSpec
    budgets: BudgetSpec


class SuiteManifest(StrictModel):
    schema_version: Literal[1]
    name: str = Field(min_length=1)
    scenario_ids: list[str] = Field(min_length=1)
    required_difficulty_counts: dict[Difficulty, int] = Field(default_factory=dict)


class ArtifactReference(StrictModel):
    path: str
    sha256: str
    size_bytes: int = Field(ge=0)
    media_type: str | None = None


class NormalizedEvent(StrictModel):
    sequence: int = Field(ge=1)
    event_type: str
    elapsed_ms: float = Field(ge=0)
    namespace: list[str] = Field(default_factory=list)
    data: Any


class TraceEvent(StrictModel):
    schema_version: Literal[2] = 2
    sequence: int = Field(ge=1)
    kind: Literal[
        "user_message",
        "agent_step",
        "tool_call",
        "tool_result",
        "assistant_message",
        "error",
        "turn_complete",
    ]
    elapsed_ms: float | None = Field(default=None, ge=0)
    payload: Any


class ScoreComponent(StrictModel):
    name: str
    points: float = Field(ge=0)
    max_points: float = Field(gt=0)
    evidence: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def points_do_not_exceed_maximum(self) -> ScoreComponent:
        if self.points > self.max_points:
            raise ValueError("component points cannot exceed max_points")
        return self


class DeterministicScore(StrictModel):
    components: list[ScoreComponent]
    total_points: float = Field(ge=0, le=70)
    hard_failures: list[HardFailure] = Field(default_factory=list)


class FailureRecord(StrictModel):
    kind: str
    message: str
    retryable: bool


class RuntimeSummary(StrictModel):
    duration_ms: float = Field(ge=0)
    turns_completed: int = Field(ge=0)


class CaseArtifact(StrictModel):
    schema_version: Literal[2] = 2
    case_run_id: str = Field(min_length=1)
    scenario_id: str = Field(min_length=1)
    repetition: int = Field(ge=1)
    status: CaseStatus
    started_at: datetime
    completed_at: datetime | None = None
    thread_id: str | None = None
    scenario_snapshot: dict[str, Any]
    public_inputs: list[UserTurn]
    model_aliases: dict[str, str] = Field(default_factory=dict)
    runtime: RuntimeSummary
    failure: FailureRecord | None = None
    trace: ArtifactReference
    deterministic: DeterministicScore | None = None
    semantic_references: list[ArtifactReference] = Field(default_factory=list)
    verdict: CaseStatus | None = None


class RunIndexEntry(StrictModel):
    case_run_id: str = Field(min_length=1)
    scenario_id: str = Field(min_length=1)
    repetition: int = Field(ge=1)
    status: CaseStatus
    artifact_dir: str = Field(min_length=1)
    case_path: str = Field(min_length=1)


class RunIndex(StrictModel):
    schema_version: Literal[2] = 2
    run_id: str = Field(min_length=1)
    suite: str = Field(min_length=1)
    evaluator: str = Field(min_length=1)
    profile: ExecutionProfile = ExecutionProfile.LIVE_SERVER
    debug: bool = False
    created_at: datetime | None = None
    cases: list[RunIndexEntry]


class EvidenceDeduction(StrictModel):
    criterion: str
    points: float = Field(ge=0)
    reason: str
    evidence: list[str] = Field(default_factory=list)


class SemanticEvaluation(StrictModel):
    evaluator_id: str
    status: EvaluatorStatus
    faithful_synthesis_points: float = Field(default=0, ge=0, le=15)
    contextual_coherence_points: float = Field(default=0, ge=0, le=10)
    clarity_points: float = Field(default=0, ge=0, le=5)
    deductions: list[EvidenceDeduction] = Field(default_factory=list)
    error: str | None = None
    provenance: dict[str, Any] = Field(default_factory=dict)

    @property
    def total_points(self) -> float:
        return (
            self.faithful_synthesis_points
            + self.contextual_coherence_points
            + self.clarity_points
        )


class FinalCaseResult(StrictModel):
    scenario_id: str
    repetition: int = Field(ge=1)
    status: CaseStatus
    deterministic: DeterministicScore
    semantic: list[SemanticEvaluation] = Field(default_factory=list)
    combined_points: float = Field(ge=0, le=100)
    evidence: list[str] = Field(default_factory=list)


class RunSummary(StrictModel):
    schema_version: Literal[1]
    run_id: str
    suite: str
    status: CaseStatus
    cases: list[FinalCaseResult]
    difficulty_counts: dict[Difficulty, int] = Field(default_factory=dict)
    capability_scores: dict[str, float] = Field(default_factory=dict)
    modality_scores: dict[str, float] = Field(default_factory=dict)
    harness_health: dict[str, Any] = Field(default_factory=dict)
