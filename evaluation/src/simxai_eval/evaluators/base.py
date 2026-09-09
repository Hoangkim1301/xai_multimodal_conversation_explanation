from __future__ import annotations

from pathlib import Path
from typing import Protocol

from simxai_eval.contracts import SemanticEvaluation


class CodingAgentEvaluator(Protocol):
    evaluator_id: str

    def evaluate(
        self,
        artifact_dir: Path,
        rubric_path: Path | None = None,
    ) -> SemanticEvaluation:
        ...
