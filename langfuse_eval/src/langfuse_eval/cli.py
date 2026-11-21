"""Command-line interface for the langfuse_eval package.

Subcommands are implemented incrementally; each stub raises until its task
implements it.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any


def _run_convert(args: argparse.Namespace) -> int:
    from langfuse_eval.convert import run_convert

    summary = run_convert(
        cases_dir=args.cases_dir,
        out_dir=args.out,
        suites_dir=args.suites_dir,
        suites_out=args.suites_out,
    )
    print(f"converted {summary['cases']} cases, {summary['suites']} suite manifests")
    return 0


def _run_push(args: argparse.Namespace) -> int:
    from langfuse_eval.push import PushError, push_scenarios

    try:
        summary = push_scenarios(
            scenarios_dir=args.scenarios,
            suites_dir=args.suites,
            dry_run=args.dry_run,
        )
    except PushError as exc:
        print(f"push failed: {exc}", file=sys.stderr)
        return 1
    print(f"pushed {summary['written']} items into {summary['datasets']} datasets")
    return 0


def _run_run(args: argparse.Namespace) -> int:
    from langfuse_eval.run import start_run
    from langfuse_eval.run_evaluators import make_item_evaluator, make_run_evaluator

    evaluators = [make_item_evaluator()]
    try:
        if args.inprocess_judge:
            from langfuse_eval.judge_inprocess import (
                default_reasons_path,
                make_judge_item_evaluator,
            )

            stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
            reasons = default_reasons_path(stamp)
            evaluators.append(make_judge_item_evaluator(reasons_path=reasons))
            print(f"judge reasons -> {reasons}")
        outcomes = start_run(
            dataset_name=args.dataset,
            dataset_version=args.version,
            repeat=args.repeat,
            limit=args.limit,
            ids=args.ids.split(",") if args.ids else None,
            evaluators=evaluators,
            run_evaluators=[make_run_evaluator()],
        )
    except (RuntimeError, ValueError) as exc:
        print(f"run failed: {exc}", file=sys.stderr)
        return 1
    for outcome in outcomes:
        print(f"experiment {outcome.name}: {outcome.experiment_url}")
        print(outcome.result.format())
    return 0


def _experiment_items_for_run(client: Any, run_name: str) -> list[Any]:
    """All experiment items of one run.

    The experiment item id equals the Langfuse dataset item id, which equals
    the scenario id — the join key recorded in ``langfuse_eval/judges/README.md``.
    """
    since = datetime.now(UTC) - timedelta(days=30)
    # The 30-day window accumulates non-deletable experiment records, so the
    # name match must follow the cursor; one page is only the default 50.
    matching: list[Any] = []
    cursor: str | None = None
    while True:
        page = client.api.experiments.list(from_start_time=since, cursor=cursor)
        matching.extend(experiment for experiment in page.data if experiment.name == run_name)
        cursor = page.meta.cursor if page.meta else None
        if not cursor:
            break
    if not matching:
        raise ValueError(f"no experiment named {run_name!r} in the last 30 days")
    experiment = matching[0]
    started = experiment.start_time - timedelta(seconds=1)
    items: list[Any] = []
    cursor: str | None = None
    while True:
        page = client.api.experiments.list_items(
            from_start_time=started,
            experiment_id=experiment.id,
            fields="io",
            limit=100,
            cursor=cursor,
        )
        items.extend(page.data)
        cursor = page.meta.cursor if page.meta else None
        if not cursor:
            return items


def _scores_for_items(client: Any, items: Sequence[Any]) -> dict[str, dict[str, Any]]:
    """Per experiment item, the latest value of every score on its trace.

    Judge scores do not appear in the experiment items' embedded score list on
    Langfuse 4.77.0 (recorded in ``langfuse_eval/judges/README.md``), so the
    scores are fetched per item trace. Re-runs leave several scores per name on
    a trace; the highest ``updated_at`` wins.
    """
    scores_by_item: dict[str, dict[str, Any]] = {}
    for item in items:
        values: dict[str, Any] = {}
        cursor: str | None = None
        while True:
            page = client.api.scores.get_many(trace_id=item.trace_id, limit=100, cursor=cursor)
            for score in page.data:
                existing = values.get(score.name)
                if existing is None or score.updated_at >= existing[1]:
                    values[score.name] = (score.value, score.updated_at)
            cursor = page.meta.cursor if page.meta else None
            if not cursor:
                break
        scores_by_item[item.experiment_item_id] = {
            name: value for name, (value, _) in values.items()
        }
    return scores_by_item


def _run_snapshot(args: argparse.Namespace) -> int:
    from langfuse_eval.langfuse_client import get_client
    from langfuse_eval.snapshot import SNAPSHOT_DIR, export_latest

    out = args.out or SNAPSHOT_DIR / f"{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}.json"
    try:
        snap = export_latest(get_client(), args.suites, out, days=args.days)
    except RuntimeError as exc:
        print(f"snapshot failed: {exc}", file=sys.stderr)
        return 1
    print(f"snapshot -> {out}: {len(snap['cases'])} cases, missing {snap['missing']}")
    return 0


def _run_report(args: argparse.Namespace) -> int:
    from langfuse_eval.langfuse_client import get_client
    from langfuse_eval.report import (
        compare_models,
        default_hard_scores,
        group_runs_by_model,
        pass_by_item,
        pass_pow_k,
        rubric_change_warnings,
        rubric_hashes,
        rubric_hashes_from_text,
    )

    hard_scores = list(args.hard) if args.hard else list(default_hard_scores())
    try:
        client = get_client()
        scores_by_run: dict[str, dict[str, dict[str, Any]]] = {}
        for run_name in args.runs:
            items = _experiment_items_for_run(client, run_name)
            scores_by_run[run_name] = _scores_for_items(client, items)
    except (RuntimeError, ValueError) as exc:
        print(f"report failed: {exc}", file=sys.stderr)
        return 1

    verdicts_by_run = {
        run_name: pass_by_item(scores, hard_scores) for run_name, scores in scores_by_run.items()
    }
    verdicts_by_model: dict[str, dict[str, str]] = {}
    for model, run_names in group_runs_by_model(list(verdicts_by_run)).items():
        verdicts_by_model[model] = pass_pow_k([verdicts_by_run[name] for name in run_names])

    for row in compare_models(verdicts_by_model):
        columns = " | ".join(f"{model}={row[model]}" for model in sorted(verdicts_by_model))
        print(f"{row['item']}: {columns}")

    for model, run_names in group_runs_by_model(list(verdicts_by_run)).items():
        verdict = verdicts_by_model[model]
        passes = sum(1 for value in verdict.values() if value == "pass")
        items = len(next(iter(verdicts_by_model.values()), {}))
        print()
        print(f"{model}: pass^k over {len(run_names)} run(s): {passes}/{items} items pass")

    try:
        recorded = rubric_hashes_from_text(
            (Path(args.rubrics) / "README.md").read_text(encoding="utf-8")
        )
        if recorded:
            for warning in rubric_change_warnings(recorded, rubric_hashes(Path(args.rubrics))):
                print(warning)
        else:
            print(
                "(no rubric baseline recorded yet; hashes will be recorded with the baseline run)"
            )
    except OSError as exc:
        print(f"rubric hash check skipped: {exc}", file=sys.stderr)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="simxai-langfuse-eval",
        description="Convert SIMXAI scenarios and push them as Langfuse dataset items.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    convert = subparsers.add_parser(
        "convert",
        help="Convert the existing evaluation scenarios into the dataset-item schema.",
    )
    convert.add_argument(
        "--cases-dir",
        default="evaluation/scenarios/cases",
        help="Directory containing the existing scenario YAML files (read-only).",
    )
    convert.add_argument(
        "--out",
        default="langfuse_eval/scenarios",
        help="Output directory for the converted scenario YAML files.",
    )
    convert.add_argument(
        "--suites-dir",
        default="evaluation/scenarios/suites",
        help="Directory containing the existing suite manifests (read-only).",
    )
    convert.add_argument(
        "--suites-out",
        default="langfuse_eval/suites",
        help="Output directory for the converted suite manifests.",
    )
    convert.set_defaults(handler=_run_convert)

    push = subparsers.add_parser(
        "push",
        help="Validate scenarios and upsert them as Langfuse dataset items.",
    )
    push.add_argument(
        "--scenarios",
        default="langfuse_eval/scenarios",
        help="Directory containing the new-schema scenario YAML files.",
    )
    push.add_argument(
        "--suites",
        default="langfuse_eval/suites",
        help="Directory containing the suite manifests.",
    )
    push.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate everything without calling Langfuse.",
    )
    push.set_defaults(handler=_run_push)

    run = subparsers.add_parser(
        "run",
        help="Run a Langfuse dataset as experiments over the live SIMXAI app.",
    )
    run.add_argument("--dataset", required=True, help="Dataset name, e.g. simxai/smoke.")
    run.add_argument(
        "--version",
        default=None,
        help="ISO timestamp pinning the dataset version (UTC).",
    )
    run.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="Number of experiments to start (one per repetition).",
    )
    run.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Slice the dataset to the first N items for a smoke run.",
    )
    run.add_argument(
        "--ids",
        default=None,
        help="Comma-separated dataset item ids; run only those items.",
    )
    run.add_argument(
        "--inprocess-judge",
        action="store_true",
        help=(
            "Spike: also run the five LLM judges in-process as item evaluators "
            "(scores named <rubric>_inproc) and write their reasons to "
            "langfuse_eval/judge-reasons/. Needs LLM_BASE_URL and LLM_API_KEY; "
            "JUDGE_INPROC_MODEL overrides the model (default deepseek-v4-pro)."
        ),
    )
    run.set_defaults(handler=_run_run)

    report = subparsers.add_parser(
        "report",
        help="Compare pass^k verdicts across runs, one column per model.",
    )
    report.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="Experiment run names, e.g. gpt-oss-120b__20261111-220917__r1.",
    )
    report.add_argument(
        "--hard",
        nargs="+",
        default=None,
        help="Hard score names; defaults to the 13 Plan 3 hard scores.",
    )
    report.add_argument(
        "--rubrics",
        default="langfuse_eval/judges",
        help="Directory holding the judge prompt files; their hashes are compared "
        "against the ones recorded in the sibling README.md.",
    )
    report.set_defaults(handler=_run_report)

    snapshot = subparsers.add_parser(
        "snapshot",
        help="Export the latest stored run of every scenario to one local JSON file.",
    )
    snapshot.add_argument("--out", type=Path, default=None, help="Output file.")
    snapshot.add_argument("--suites", type=Path, default=Path("langfuse_eval/suites"))
    snapshot.add_argument("--days", type=int, default=30, help="How far back to look for runs.")
    snapshot.set_defaults(handler=_run_snapshot)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except NotImplementedError as exc:
        print(f"not implemented yet: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
