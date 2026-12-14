"""python -m scenario_gen run --models heart-risk --count 5 --out runs/try1"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .backends.coding_agent import CodingAgentBackend
from .backends.stub import StubBackend
from .graph import Config, build_graph
from .plan import plan as make_plan
from .profile import available_models, load_profile
from .shapes import load_seed_shapes
from .validator import LLMValidator, StubValidator, validator_config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="scenario_gen")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("models", help="list uploaded models")
    push = sub.add_parser("push", help="push a run folder to Langfuse (dataset simxai/generated)")
    push.add_argument("folder", type=Path)
    push.add_argument("--dry-run", action="store_true")
    run = sub.add_parser("run", help="generate scenarios")
    run.add_argument("--models", nargs="+", help="catalog names")
    run.add_argument("--all", action="store_true", help="use every uploaded model")
    run.add_argument("--seeds", nargs="*", default=[], type=Path)
    run.add_argument("--count", type=int)
    run.add_argument("--per-model", type=int)
    run.add_argument("--rng-seed", type=int, default=13)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--yes", action="store_true")
    run.add_argument("--dry-run", action="store_true",
                     help="stub agent and validator (development only, flagged in manifest)")
    args = ap.parse_args(argv)

    if args.cmd == "models":
        print("\n".join(available_models()))
        return 0

    if args.cmd == "push":
        return push_folder(args.folder, args.dry_run)

    models = available_models() if args.all else (args.models or [])
    if args.dry_run:
        backend, validator = StubBackend(), StubValidator()
    else:
        if not CodingAgentBackend.available():
            print("preflight: coding agent CLI not found (set SCENARIO_GEN_AGENT_CMD)")
            return 2
        config = validator_config()
        if config is None:
            print("preflight: no validator LLM (set VALIDATOR_LLM_* or LLM_*)")
            return 2
        backend, validator = CodingAgentBackend(), LLMValidator(config)

    try:
        profiles = [load_profile(m) for m in models]
        specs = make_plan(profiles, load_seed_shapes(args.seeds), args.count, args.per_model,
                          args.rng_seed)
    except Exception as exc:
        print(f"preflight: {exc}")
        return 2
    print(f"{len(specs)} cases planned:")
    for s in specs:
        print(f"  {s.index:03d} {s.model:<24} {' -> '.join(s.shape)}")
    if not args.yes and sys.stdin.isatty() and input("run? [y/N] ").lower() != "y":
        return 1

    cfg = Config(models=models, out=args.out, backend=backend, validator=validator,
                 count=args.count, per_model=args.per_model, seeds=args.seeds,
                 rng_seed=args.rng_seed, dry_run=args.dry_run)
    final = build_graph(cfg).invoke({}, {"recursion_limit": len(specs) * 2 + 20})
    print(f"accepted {len(final['accepted'])}/{len(specs)}; funnel {final['funnel']}")
    for d in final["dropped"]:
        print(f"  dropped {d['id']}: {d['reasons']}")
    return 0


def push_folder(folder: Path, dry_run: bool) -> int:
    """The harness wants a suite manifest; build it from the YAML files, in a temp dir."""
    import tempfile

    import yaml
    from langfuse_eval.cli import main as eval_main

    ids = sorted(yaml.safe_load(p.read_text(encoding="utf-8"))["id"] for p in folder.glob("*.yaml"))
    if not ids:
        print(f"no scenario files in {folder}")
        return 2
    with tempfile.TemporaryDirectory(prefix="scenario_gen_suites_") as tmp:
        manifest = {"schema_version": 1, "name": "generated", "scenario_ids": ids,
                    "source": "scenario_gen"}
        (Path(tmp) / "generated.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
        argv = ["push", "--scenarios", str(folder), "--suites", tmp]
        return eval_main(argv + (["--dry-run"] if dry_run else []))
