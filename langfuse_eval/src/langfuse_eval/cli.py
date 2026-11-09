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
