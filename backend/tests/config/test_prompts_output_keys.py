"""Guards the tool-output key names quoted in SYSTEM_PROMPT against drift in backend/src."""

import re
from pathlib import Path

from src.config.prompts import SYSTEM_PROMPT

BACKEND_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = BACKEND_DIR / "src"
PROMPT_FILE = SRC_DIR / "config" / "prompts.py"

# Tool-output keys that SYSTEM_PROMPT tells the model to read, show or copy. Each one must be
# produced somewhere under backend/src/ outside prompts.py (as a dict key or keyword argument).
PROMPT_OUTPUT_KEYS = (
    "top_tokens",
    "mean_abs_weight",
    "original_class_terms",
    "suggested_replacements",
    "tested_text",
    "counterfactuals",
    "new_sentences",
    "supporting_tokens",
    "opposing_tokens",
    "editable_positions",
    "protected_entities",
    "entity_preservation_verified",
    "candidate_attempts",
    "predicted_label",
    "target_probability",
    "rejection_reasons",
    "status",
    "reason",
    "confidence",
    "stable_cases",
    "borderline_cases",
    "current_class_probability",
    "prediction_margin",
    "stable_note",
    "strongest_same_label_cases",
    "borderline_note",
    "closest_to_boundary_cases",
    "top_regions",
    "preprocessing_applied",
    "sample_num",
    "n_steps",
    "baseline",
    "convergence_delta",
    "conceptual_edits",
    "edit_steps",
    "counterfactual_status",
    "planned_edits",
    "grounding_note",
    "warnings",
    "step_confidence_gain",
    "cumulative_confidence_gain",
    "actual_prediction",
    "modality",
)


def _source_outside_prompt() -> str:
    return "\n".join(
        path.read_text(encoding="utf-8", errors="ignore")
        for path in sorted(SRC_DIR.rglob("*.py"))
        if path != PROMPT_FILE
    )


def _produced_in_source(key: str, source: str) -> bool:
    return re.search(rf"[\"']{key}[\"']|\b{key}\s*=(?!=)", source) is not None


def test_listed_output_keys_are_still_named_in_system_prompt():
    for key in PROMPT_OUTPUT_KEYS:
        assert re.search(rf"\b{key}\b", SYSTEM_PROMPT), f"{key} is no longer in SYSTEM_PROMPT"


def test_prompt_output_keys_are_produced_by_backend_source():
    source = _source_outside_prompt()
    missing = [key for key in PROMPT_OUTPUT_KEYS if not _produced_in_source(key, source)]

    assert not missing, f"named in SYSTEM_PROMPT but not found under backend/src/: {missing}"
