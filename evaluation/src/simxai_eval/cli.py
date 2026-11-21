from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid
from collections import Counter
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

from simxai_eval.api_client import EvalApiClient
from simxai_eval.artifacts import ArtifactWriter, sha256_path
from simxai_eval.contracts import (
    ArtifactReference,
    CaseArtifact,
    RunIndex,
    RunIndexEntry,
    RunSummary,
    Scenario,
)
from simxai_eval.evaluators.command import (
    CommandEvaluator,
    load_evaluator_specs,
)
from simxai_eval.events import TraceEvent, load_observed_trace
from simxai_eval.human_review import CaseReview, write_human_review
from simxai_eval.langgraph_observer import LangGraphObserver
from simxai_eval.reports import write_run_report
from simxai_eval.runner import run_suite
from simxai_eval.schema_io import find_scenario_path, load_scenario, load_suite
from simxai_eval.scoring.aggregate import aggregate_case, aggregate_run
from simxai_eval.scoring.deterministic import score_deterministic


def _find_repository_root() -> Path:
    """Find the checkout when the evaluation package is installed as a wheel."""
    candidates = (Path.cwd(), Path(__file__).resolve().parents[3])
    for candidate in candidates:
        if (candidate / "evaluation" / "scenarios").is_dir():
            return candidate
    return candidates[-1]


REPOSITORY_ROOT = _find_repository_root()
EVALUATION_ROOT = REPOSITORY_ROOT / "evaluation"
SCENARIO_ROOT = EVALUATION_ROOT / "scenarios"
RESULTS_ROOT = EVALUATION_ROOT / "results"
RUBRIC_PATH = EVALUATION_ROOT / "semantic-rubric.md"
EVALUATOR_CONFIG = EVALUATION_ROOT / "config" / "evaluators.example.yaml"
SEMANTIC_SCHEMA = EVALUATION_ROOT / "schemas" / "semantic-evaluation.schema.json"


def load_named_suite(name: str) -> tuple[object, list[Scenario]]:
    manifest = load_suite(SCENARIO_ROOT / "suites" / f"{name}.yaml")
    scenarios = [
        load_scenario(find_scenario_path(SCENARIO_ROOT / "cases", scenario_id))
        for scenario_id in manifest.scenario_ids
    ]
    allowed_suites = {manifest.name}
    # Nightly and release are views over the canonical smoke corpus.
    if manifest.name in {"nightly", "release"}:
        allowed_suites.add("smoke")
    missing = [scenario.id for scenario in scenarios if scenario.suite not in allowed_suites]
    if missing:
        raise ValueError(f"Scenarios have an unexpected suite value: {missing}")
    return manifest, scenarios


def _coverage_text(scenarios: list[Scenario]) -> str:
    counts = Counter(scenario.difficulty.value for scenario in scenarios)
    order = ("basic", "standard", "complex", "adversarial")
    return ", ".join(f"{name}={counts[name]}" for name in order)


def _validate_suite(name: str) -> tuple[object, list[Scenario]]:
    manifest, scenarios = load_named_suite(name)
    actual = Counter(scenario.difficulty for scenario in scenarios)
    if manifest.required_difficulty_counts and actual != Counter(
        manifest.required_difficulty_counts
    ):
        raise ValueError(f"Suite {name!r} difficulty coverage differs from its manifest")
    return manifest, scenarios


def _new_run_id(suite: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"run-{stamp}-{suite}-{uuid.uuid4().hex[:8]}"


async def _execute_run(args: argparse.Namespace, scenarios: list[Scenario]) -> str:
    from langgraph_sdk import get_client

    run_id = _new_run_id(args.suite)
    run_root = RESULTS_ROOT / "runs" / run_id
    observer = LangGraphObserver(get_client(url=args.langgraph_url))
    api = EvalApiClient(args.api_url)
    try:
        artifacts = await run_suite(
            scenarios,
            observer,
            api,
            run_root / "cases",
            max_concurrency=args.max_concurrency,
            debug=args.debug,
        )
    finally:
        await api.aclose()

    root = run_root.resolve()
    entries = []
    for artifact in artifacts:
        artifact_dir = Path(artifact.artifact_dir).resolve()  # noqa: ASYNC240 — local artifact metadata.
        case_path = Path(artifact.case_path).resolve()  # noqa: ASYNC240 — local artifact metadata.
        if root not in artifact_dir.parents or root not in case_path.parents:
            raise ValueError("Case artifact path escapes the run root")
        entries.append(
            RunIndexEntry(
                case_run_id=artifact.case_run_id,
                scenario_id=artifact.scenario_id,
                repetition=artifact.repetition,
                status=artifact.status,
                artifact_dir=artifact_dir.relative_to(root).as_posix(),
                case_path=case_path.relative_to(root).as_posix(),
            )
        )
    index = RunIndex(
        run_id=run_id,
        suite=args.suite,
        evaluator=args.evaluator,
        profile=args.profile,
        debug=args.debug,
        created_at=datetime.now(timezone.utc),
        cases=entries,
    )
    ArtifactWriter(run_root).write_json("run-index.json", index)
    return run_id


def _run_command(args: argparse.Namespace) -> int:
    _, scenarios = _validate_suite(args.suite)
    if args.dry_run:
        print(f"Dry run: {len(scenarios)} scenarios for {args.suite}; {_coverage_text(scenarios)}")
        return 0
    run_id = asyncio.run(_execute_run(args, scenarios))
    print(f"Created evaluation run: {run_id}")
    return 0


def _read_run_index(run_id: str) -> tuple[Path, RunIndex]:
    run_root = RESULTS_ROOT / "runs" / run_id
    index_path = run_root / "run-index.json"
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    version = payload.get("schema_version")
    if version != 2:
        raise ValueError(f"Unsupported run index schema version {version}; expected version 2")
    index = RunIndex.model_validate(payload)
    if index.run_id != run_id:
        raise ValueError("Run index ID does not match the requested run ID")
    return run_root, index


def _resolve_relative_path(root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe artifact reference: {relative}")
    resolved_root = root.resolve()
    resolved = (resolved_root / path).resolve()
    if resolved == resolved_root or resolved_root not in resolved.parents:
        raise ValueError(f"Unsafe artifact reference: {relative}")
    return resolved


def _load_case_trace(case_path: Path) -> tuple[CaseArtifact, list[TraceEvent]]:
    case = CaseArtifact.model_validate_json(case_path.read_text(encoding="utf-8"))
    trace_path = _resolve_relative_path(case_path.parent, case.trace.path)
    if not trace_path.is_file():
        raise ValueError(f"Canonical trace is missing: {trace_path}")
    actual_hash = sha256_path(trace_path)
    if actual_hash != case.trace.sha256:
        raise ValueError(
            f"Canonical trace hash mismatch for {case.case_run_id}: "
            f"expected {case.trace.sha256}, got {actual_hash}"
        )
    actual_size = trace_path.stat().st_size
    if actual_size != case.trace.size_bytes:
        raise ValueError(
            f"Canonical trace size mismatch for {case.case_run_id}: "
            f"expected {case.trace.size_bytes}, got {actual_size}"
        )
    events = [
        TraceEvent.model_validate_json(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return case, events


def _score_command(args: argparse.Namespace) -> int:
    run_root, index = _read_run_index(args.run_id)
    manifest, scenarios = _validate_suite(index.suite)
    scenarios_by_id = {scenario.id: scenario for scenario in scenarios}
    expected = Counter(scenario.id for scenario in scenarios for _ in range(scenario.repetitions))
    observed = Counter(case.scenario_id for case in index.cases)
    complete = expected == observed and set(manifest.scenario_ids) == set(expected)

    evaluator = None
    if args.evaluator != "none":
        specs = load_evaluator_specs(EVALUATOR_CONFIG)
        if args.evaluator not in specs:
            raise ValueError(f"Unknown evaluator: {args.evaluator}")
        evaluator = CommandEvaluator(
            specs[args.evaluator],
            workspace_root=EVALUATION_ROOT / ".evaluator-workspaces",
            schema_path=SEMANTIC_SCHEMA,
        )
    results = []
    for entry in index.cases:
        scenario = scenarios_by_id[entry.scenario_id]
        case_path = _resolve_relative_path(run_root, entry.case_path)
        entry_artifact_dir = _resolve_relative_path(run_root, entry.artifact_dir)
        if entry_artifact_dir != case_path.parent.resolve():
            raise ValueError(f"Case artifact directory mismatch for {case_path}")
        case, events = _load_case_trace(case_path)
        if case.case_run_id != entry.case_run_id:
            raise ValueError(f"Case ID mismatch for {case_path}")
        trace = load_observed_trace(events)
        deterministic = score_deterministic(scenario, trace)
        artifact_dir = case_path.parent
        semantic = []
        semantic_references: list[ArtifactReference] = []
        if evaluator is not None:
            semantic.append(evaluator.evaluate(artifact_dir, RUBRIC_PATH))
            semantic_path = ArtifactWriter(artifact_dir).write_json(
                "semantic-evaluations.json",
                semantic,
            )
            semantic_references.append(
                ArtifactReference(
                    path="semantic-evaluations.json",
                    sha256=sha256_path(semantic_path),
                    size_bytes=semantic_path.stat().st_size,
                    media_type="application/json",
                )
            )
        result = aggregate_case(
            deterministic=deterministic,
            semantic=semantic,
            critical=scenario.severity.value == "critical",
            scenario_id=scenario.id,
            repetition=entry.repetition,
        )
        ArtifactWriter(artifact_dir).replace_json(
            "case.json",
            case.model_copy(
                update={
                    "deterministic": deterministic,
                    "semantic_references": semantic_references,
                    "verdict": result.status,
                }
            ),
        )
        results.append(result)

    summary = aggregate_run(
        args.run_id,
        index.suite,
        results,
        scenarios_by_id,
    )
    health = dict(summary.harness_health)
    health["suite_complete"] = complete
    health["semantic_evaluation_present"] = evaluator is not None
    summary = summary.model_copy(update={"harness_health": health})
    ArtifactWriter(run_root).write_json("score-summary.json", summary)
    if not complete or evaluator is None:
        print(
            f"Scored {len(results)} cases for {args.run_id}; "
            "release verdict withheld (suite incomplete or semantic evaluation absent)."
        )
    else:
        print(f"Scored {len(results)} cases: {summary.status.value}")
    return 0


def _report_command(args: argparse.Namespace) -> int:
    run_root, index = _read_run_index(args.run_id)
    score_path = run_root / "score-summary.json"
    summary = RunSummary.model_validate_json(score_path.read_text(encoding="utf-8"))
    report_path = write_run_report(
        summary,
        run_root,
        reproduce_command=f"simxai-eval report --run-id {args.run_id}",
    )
    print(f"Report: {report_path}")
    review_path = write_human_review(
        summary, _collect_case_reviews(run_root, index, summary), run_root
    )
    print(f"Human review: {review_path}")
    return 0


def _collect_case_reviews(run_root: Path, index: RunIndex, summary: RunSummary) -> list[CaseReview]:
    _, scenarios = _validate_suite(index.suite)
    scenarios_by_id = {scenario.id: scenario for scenario in scenarios}
    results = {(case.scenario_id, case.repetition): case for case in summary.cases}
    reviews = []
    for entry in index.cases:
        result = results.get((entry.scenario_id, entry.repetition))
        if result is None or entry.scenario_id not in scenarios_by_id:
            continue
        _, events = _load_case_trace(_resolve_relative_path(run_root, entry.case_path))
        reviews.append(
            CaseReview(
                scenario=scenarios_by_id[entry.scenario_id],
                result=result,
                trace=load_observed_trace(events),
                repetition=entry.repetition,
            )
        )
    return reviews


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="simxai-eval")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate")
    validate.add_argument("--suite", required=True)

    run = subparsers.add_parser("run")
    run.add_argument("--suite", required=True)
    run.add_argument("--profile", choices=["live_server"], default="live_server")
    run.add_argument("--langgraph-url", default="http://127.0.0.1:8123")
    run.add_argument("--api-url", default="http://127.0.0.1:8001")
    run.add_argument("--evaluator", default="none")
    run.add_argument("--max-concurrency", type=int, default=4)
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--debug", action="store_true")

    score = subparsers.add_parser("score")
    score.add_argument("--run-id", required=True)
    score.add_argument("--evaluator", default="none")

    report = subparsers.add_parser("report")
    report.add_argument("--run-id", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "validate":
            _, scenarios = _validate_suite(args.suite)
            print(f"{len(scenarios)} valid scenarios for {args.suite}; {_coverage_text(scenarios)}")
            return 0
        if args.command == "run":
            return _run_command(args)
        if args.command == "score":
            return _score_command(args)
        if args.command == "report":
            return _report_command(args)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"simxai-eval: {exc}", file=sys.stderr)
        return 2
    raise AssertionError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
