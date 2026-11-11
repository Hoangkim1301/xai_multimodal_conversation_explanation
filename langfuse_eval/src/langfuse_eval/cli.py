"""Command-line interface for the langfuse_eval package.

Subcommands are implemented incrementally; each stub raises until its task
implements it.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence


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

    try:
        outcomes = start_run(
            dataset_name=args.dataset,
            dataset_version=args.version,
            repeat=args.repeat,
            limit=args.limit,
            evaluators=[make_item_evaluator()],
            run_evaluators=[make_run_evaluator()],
        )
    except (RuntimeError, ValueError) as exc:
        print(f"run failed: {exc}", file=sys.stderr)
        return 1
    for outcome in outcomes:
        print(f"experiment {outcome.name}: {outcome.experiment_url}")
        print(outcome.result.format())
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
    run.set_defaults(handler=_run_run)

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
