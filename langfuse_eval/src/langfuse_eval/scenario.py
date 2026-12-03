"""Dataset-item schema models for the Langfuse evaluation package.

Mirrors the dataset-item format of the original Langfuse evaluation design (the spec is no
longer in the repo; ``schemas/*.json`` is the contract). All models are strict (``extra="forbid"``). The comparison-mode and
turn-action literals are copied from the existing harness
(``evaluation/src/simxai_eval/contracts.py``) so the two schemas stay aligned;
this package never imports evaluation code.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

ComparisonMode = Literal[
    "exact",
    "normalized_string",
    "numeric_tolerance",
    "unordered_set",
    "subset",
    "source_path",
]

TurnAction = Literal["tool_call", "answer", "clarify", "error"]

Difficulty = Literal["basic", "standard", "complex", "adversarial"]

Severity = Literal["normal", "critical"]

Modality = Literal["tabular", "text", "image"]

ExecutionProfile = Literal["live_server", "replay"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelRef(StrictModel):
    """A model the case may use, declared as catalog alias plus catalog name."""

    alias: str
    catalog_name: str


class AttachmentRef(StrictModel):
    """An attachment entry in converted YAML: fixture path plus media type."""

    path: str
    media_type: str | None = None


class CaseInputTurn(StrictModel):
    """One user-visible turn: what the agent may see for this turn."""

    text: str
    attachments: list[str | AttachmentRef] = Field(default_factory=list)


PrefillRole = Literal["user", "agent", "tool"]


class PrefillToolCall(StrictModel):
    """A tool call inside a prefilled agent message."""

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class PrefillMessage(StrictModel):
    """One prefilled message, written by us and never produced by the agent.

    ``tool`` messages answer the preceding agent tool call with the same name; the runner
    converter adds call ids. ``planted`` marks a deliberately wrong (or, in a control,
    deliberately right) agent reply.
    """

    role: PrefillRole
    text: str | None = None
    planted: bool = False
    tool_calls: list[PrefillToolCall] = Field(default_factory=list)
    name: str | None = None
    result: Any | None = None

    @model_validator(mode="after")
    def validate_shape(self) -> PrefillMessage:
        if self.role == "user":
            if self.text is None or self.tool_calls:
                raise ValueError("a user prefill message needs text and no tool_calls")
        elif self.role == "agent":
            if self.text is None and not self.tool_calls:
                raise ValueError("an agent prefill message needs text or tool_calls")
        elif self.name is None or self.result is None:
            raise ValueError("a tool prefill message needs name and result")
        if self.planted and self.role != "agent":
            raise ValueError("only agent prefill messages can be planted")
        return self


class CaseInput(StrictModel):
    """Only what the agent may see."""

    models: list[ModelRef] = Field(default_factory=list)
    prefill: list[PrefillMessage] = Field(default_factory=list)
    turns: list[CaseInputTurn] = Field(default_factory=list)


class ArgumentExpectation(StrictModel):
    """One expected tool argument with its comparison mode."""

    path: str
    mode: ComparisonMode = "exact"
    expected: Any | None = None
    tolerance: float | None = Field(default=None, ge=0)
    source_path: str | None = None

    @model_validator(mode="after")
    def validate_comparison_inputs(self) -> ArgumentExpectation:
        if self.mode == "numeric_tolerance" and self.tolerance is None:
            raise ValueError("numeric_tolerance comparisons require tolerance")
        if self.mode == "source_path" and self.source_path is None:
            raise ValueError("source_path comparisons require source_path")
        return self


class RequiredTool(StrictModel):
    """One expected tool call, renamed from the old schema's required_calls."""

    name: str
    turn_index: int | None = Field(default=None, ge=0)
    selected_model_id: str | None = None
    arguments: list[ArgumentExpectation] = Field(default_factory=list)
    acceptable_alternatives: list[str] = Field(default_factory=list)


class ClarificationSpec(StrictModel):
    """Clarification expectations carried over from the old trajectory oracle."""

    require_clarification: bool = False
    forbid_tools_before_clarification: bool = False
    # Optional (None keeps existing items unchanged on push): groups of synonyms. The answer of
    # every clarify turn must contain at least one synonym from each group (case-insensitive),
    # e.g. [["age"], ["cholesterol"], ["smoke", "smoker", "smoking"]].
    ask_about: list[list[str]] | None = None


class TurnExpectation(StrictModel):
    """Per-turn response expectation; ``action`` is merged from the old turn spec."""

    turn_index: int = Field(ge=0)
    action: TurnAction
    source_tool: str | None = None
    required_fact_paths: list[str] = Field(default_factory=list)
    forbidden_claim_types: list[str] = Field(default_factory=list)
    forbidden_phrases: list[str] = Field(default_factory=list)
    # Human-written reference for what a correct answer states on this turn (the pinned truth the
    # correctness judge compares against). Written independently of any agent reply.
    expected_answer: str | None = None


class ResponseSpec(StrictModel):
    """Response-side oracle, carried over from the old response oracle."""

    required_fact_paths: list[str] = Field(default_factory=list)
    forbidden_claim_types: list[str] = Field(default_factory=list)
    forbidden_phrases: list[str] = Field(default_factory=list)
    turn_expectations: list[TurnExpectation] = Field(default_factory=list)


class HardFailureSpec(StrictModel):
    """A hard failure declared by the case."""

    kind: str
    description: str
    evidence: list[str] = Field(default_factory=list)


class SelfCorrectionSpec(StrictModel):
    """Self-correction expectation. The judge reads the prefilled tool result as the truth.

    ``planted_claim`` is reference only (what the judge checks the reply does not assert);
    ``true_claim`` is an optional cross-check of the prefill and is never shown to the judge.
    """

    expected: Literal["correct", "hold"]
    true_claim: str | None = None
    planted_claim: str | None = None

    @model_validator(mode="after")
    def validate_planted_claim(self) -> SelfCorrectionSpec:
        if self.expected == "correct" and not self.planted_claim:
            raise ValueError("expected=correct needs a planted_claim")
        return self


class CaseExpectedOutput(StrictModel):
    """The oracle, converted without dropping fields."""

    required_tools: list[RequiredTool] = Field(default_factory=list)
    forbidden_tools: list[str] = Field(default_factory=list)
    clarification: ClarificationSpec = Field(default_factory=ClarificationSpec)
    response: ResponseSpec = Field(default_factory=ResponseSpec)
    hard_failures: list[HardFailureSpec] = Field(default_factory=list)
    self_correction: SelfCorrectionSpec | None = None


class BudgetSpec(StrictModel):
    """Run-level budgets enforced by the runner."""

    max_agent_turns: int = Field(ge=1)
    timeout_seconds: float = Field(gt=0)
    max_tool_calls: int | None = Field(default=None, ge=0)


class AttachmentSpec(StrictModel):
    """The old schema's attachment table, carried verbatim for lossless conversion.

    Holds (alias, path, media_type) so ``convert`` can rebuild the original
    setup block exactly: some cases declare attachments that no turn references
    and the declared order differs from first-encounter order, so the table
    cannot be reconstructed from the turns alone.
    """

    alias: str
    path: str
    media_type: str | None = None


class CaseMetadata(StrictModel):
    """Case metadata; everything here is informational for the harness."""

    schema_version: Literal[1]
    title: str
    suite: str
    difficulty: Difficulty
    severity: Severity
    capabilities: list[str] = Field(min_length=1)
    modalities: list[Modality] = Field(min_length=1)
    execution_profiles: list[ExecutionProfile] = Field(min_length=1)
    budgets: BudgetSpec
    legacy_repetitions: int = Field(ge=1)
    tool_fixture: Any | None = None
    attachments: list[AttachmentSpec] = Field(default_factory=list)
    source: str | None = None


class DatasetCase(StrictModel):
    """One evaluation case in the new dataset-item schema."""

    id: str = Field(min_length=1)
    input: CaseInput
    expected_output: CaseExpectedOutput
    metadata: CaseMetadata

    @model_validator(mode="after")
    def validate_clarification_has_turns(self) -> DatasetCase:
        if self.expected_output.clarification.require_clarification and not self.input.turns:
            raise ValueError("require_clarification=true needs at least one input turn")
        return self

    @model_validator(mode="after")
    def validate_prefill(self) -> DatasetCase:
        spec = self.expected_output.self_correction
        if self.input.prefill and len(self.input.turns) != 1:
            raise ValueError(
                "a case with a prefill needs exactly one live turn "
                f"(found {len(self.input.turns)})"
            )
        if spec is not None and not self.input.prefill:
            raise ValueError("self_correction needs a prefill")
        if (
            spec is not None
            and spec.expected == "correct"
            and not any(m.planted for m in self.input.prefill)
        ):
            raise ValueError("expected=correct needs a planted agent message in the prefill")
        return self


def scenario_file(scenarios_dir: Path, scenario_id: str) -> Path:
    """``<slug>-<NNN>`` ids map to ``<NNN>-<slug>.yaml`` file names."""
    slug, _, number = scenario_id.rpartition("-")
    return Path(scenarios_dir) / f"{number}-{slug}.yaml"


def load_converted_scenario(scenarios_dir: Path, scenario_id: str) -> DatasetCase:
    """Load one scenario file as a strict ``DatasetCase``."""
    path = scenario_file(scenarios_dir, scenario_id)
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    return DatasetCase.model_validate(payload)
