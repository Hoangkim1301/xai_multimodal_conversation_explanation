import json
from pathlib import Path
import sys

from simxai_eval.evaluators.command import CommandEvaluator, EvaluatorSpec


FAKE_EVALUATOR = Path(__file__).parent / "fixtures" / "fake_evaluator.py"
SCHEMA = Path("evaluation/schemas/semantic-evaluation.schema.json")


def make_artifact_bundle(path: Path) -> Path:
    path.mkdir(parents=True)
    files = {
        "case.json": '{"schema_version":2,"case_run_id":"case-1"}\n',
        "trace.jsonl": '{"schema_version":2,"sequence":1,"kind":"user_message","payload":{}}\n',
        "semantic-rubric.md": "Score only semantic synthesis, coherence, and clarity.\n",
    }
    for name, content in files.items():
        (path / name).write_text(content, encoding="utf-8")
    return path


def fake_evaluator_spec(mode: str, *, output_mode: str = "file") -> EvaluatorSpec:
    return EvaluatorSpec(
        evaluator_id=f"fake-{mode}",
        command=[
            sys.executable,
            str(FAKE_EVALUATOR.resolve()),
            "--mode",
            mode,
            "--output",
            "{output}",
        ],
        prompt_via="stdin",
        output_mode=output_mode,
        timeout_seconds=10,
    )


def test_evaluator_runs_in_artifact_only_workspace_and_detects_mutation(
    tmp_path: Path,
) -> None:
    artifact = make_artifact_bundle(tmp_path / "artifact")
    evaluator = CommandEvaluator(
        fake_evaluator_spec("write-extra-file"),
        workspace_root=tmp_path / "workspaces",
        schema_path=SCHEMA,
    )

    result = evaluator.evaluate(artifact)

    assert result.status == "invalid"
    assert result.error is not None
    assert "workspace mutation" in result.error
    assert not list((tmp_path / "workspaces").iterdir())


def test_invalid_semantic_json_cannot_award_points(tmp_path: Path) -> None:
    evaluator = CommandEvaluator(
        fake_evaluator_spec("invalid-json"),
        workspace_root=tmp_path / "workspaces",
        schema_path=SCHEMA,
    )

    result = evaluator.evaluate(make_artifact_bundle(tmp_path / "artifact"))

    assert result.status == "invalid"
    assert result.total_points == 0


def test_valid_semantic_result_is_schema_validated_and_persisted(tmp_path: Path) -> None:
    artifact = make_artifact_bundle(tmp_path / "artifact")
    evaluator = CommandEvaluator(
        fake_evaluator_spec("valid"),
        workspace_root=tmp_path / "workspaces",
        schema_path=SCHEMA,
    )

    result = evaluator.evaluate(artifact)

    assert result.status == "completed"
    assert result.total_points == 27
    assert not list(artifact.glob("semantic-evaluation.*.json"))
    assert not (artifact / "semantic-evaluations.json").exists()


def test_json_event_output_extracts_final_assistant_text(tmp_path: Path) -> None:
    evaluator = CommandEvaluator(
        fake_evaluator_spec("json-events", output_mode="json_events"),
        workspace_root=tmp_path / "workspaces",
        schema_path=SCHEMA,
    )

    result = evaluator.evaluate(make_artifact_bundle(tmp_path / "artifact"))

    assert result.status == "completed"
    assert result.total_points == 27


def test_evaluator_receives_only_canonical_bundle(tmp_path: Path) -> None:
    evaluator = CommandEvaluator(
        fake_evaluator_spec("inspect-inputs"),
        workspace_root=tmp_path / "workspaces",
        schema_path=SCHEMA,
    )

    result = evaluator.evaluate(make_artifact_bundle(tmp_path / "artifact"))

    assert result.status == "completed"
    assert result.provenance["workspace_files"] == [
        "case.json",
        "semantic-evaluation.schema.json",
        "semantic-rubric.md",
        "trace.jsonl",
    ]
