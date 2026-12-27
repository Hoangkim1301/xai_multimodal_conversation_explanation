"""Command line: `python -m factory_pipeline.cli <command>`."""

import argparse
import os
import shutil
import subprocess
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

from factory_pipeline import config


def dbt(*args: str) -> None:
    """Run dbt with the warehouse and lake paths set."""
    env = dict(os.environ)
    env.setdefault("DUCKDB_PATH", config.WAREHOUSE_PATH.as_posix())
    env.setdefault("LAKE_URI", config.LAKE_URI)
    if config.LAKE_URI.startswith("s3://"):
        env.setdefault("DBT_TARGET", "minio")
    config.WAREHOUSE_PATH.parent.mkdir(parents=True, exist_ok=True)
    executable = Path(sys.executable).with_name("dbt.exe" if os.name == "nt" else "dbt")
    folder = str(config.ROOT / "dbt")
    command = [str(executable), *args, "--project-dir", folder, "--profiles-dir", folder]
    subprocess.run(command, check=True, env=env)
    if args[0] in ("build", "test"):
        # Kept with the data of this run: `dbt/target` is shared, also with the test suite.
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        results = Path(folder) / "target" / "run_results.json"
        shutil.copyfile(results, config.DATA_DIR / "dbt_run_results.json")


def parse_day(text: str) -> date:
    return date.fromisoformat(text)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="factory_pipeline")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("download", help="Fetch the dataset.")
    replay = commands.add_parser("replay", help="Insert rows that arrived before a date.")
    replay.add_argument("--until", required=True, type=parse_day)
    for name in ("extract", "score"):
        sub = commands.add_parser(name)
        sub.add_argument("--from", dest="first", required=True, type=parse_day)
        sub.add_argument("--to", dest="last", type=parse_day)
    build = commands.add_parser("dbt", help="Run any dbt command, e.g. `dbt build`.")
    build.add_argument("args", nargs=argparse.REMAINDER)
    for name in ("train", "walk-forward", "dashboard", "export", "publish-alerts"):
        commands.add_parser(name)
    change = commands.add_parser("change-machine", help="Create a new SCD2 version.")
    change.add_argument("machine_id", type=int)
    change.add_argument("production_line", choices=list("ABCD"))
    change.add_argument("--at", required=True, type=parse_day)
    day = commands.add_parser("run-day", help="One daily run: replay, extract, dbt, score.")
    day.add_argument("--date", required=True, type=parse_day)
    commands.add_parser("all", help="Full first run from an empty database.")
    args = parser.parse_args(argv)

    if args.command == "download":
        from factory_pipeline.download import download

        download()
    elif args.command == "replay":
        from factory_pipeline.simulate import replay as run

        print(run(datetime.combine(args.until, datetime.min.time())))
    elif args.command == "extract":
        from factory_pipeline.extract import extract

        print(extract(args.first, args.last))
    elif args.command == "dbt":
        dbt(*(args.args or ["build"]))
    elif args.command == "train":
        from factory_pipeline.train import train

        print(train())
    elif args.command == "walk-forward":
        from factory_pipeline.evaluate import evaluate_months

        for month in evaluate_months():
            print(month["month"], "model", month["model"], "rule", month["rule"])
    elif args.command == "score":
        from factory_pipeline.score import score

        print(score(args.first, args.last), "rows scored")
    elif args.command == "export":
        from factory_pipeline.export import export

        export()
    elif args.command == "publish-alerts":
        from factory_pipeline.outbox import publish_pending

        publish_pending()
    elif args.command == "dashboard":
        from factory_pipeline.dashboard import build as build_dashboard

        print(build_dashboard())
    elif args.command == "change-machine":
        from factory_pipeline.simulate import change_machine

        change_machine(
            args.machine_id,
            args.production_line,
            datetime.combine(args.at, datetime.min.time()),
        )
    elif args.command == "run-day":
        from factory_pipeline.extract import extract
        from factory_pipeline.simulate import replay as run

        run(datetime.combine(args.date + timedelta(days=1), datetime.min.time()))
        print(extract(args.date))
        dbt("build")
        if (config.MODEL_DIR / "factory_failure_model.pkl").exists():
            from factory_pipeline.score import score

            print(score(args.date), "rows scored")
            from factory_pipeline.export import export

            export()
            from factory_pipeline.outbox import publish_pending

            publish_pending()
    elif args.command == "all":
        first_run()


def first_run() -> None:
    """History up to 30 September 2015, train, then keep Q4 for scoring and daily runs."""
    from factory_pipeline.dashboard import build as build_dashboard
    from factory_pipeline.download import download
    from factory_pipeline.export import export
    from factory_pipeline.extract import extract
    from factory_pipeline.score import score
    from factory_pipeline.simulate import replay
    from factory_pipeline.train import train

    download()
    replay(datetime(2015, 12, 1))
    extract(date(2014, 6, 1), date(2015, 11, 30))
    dbt("build")
    print(train())
    print(score(date(2015, 10, 1), date(2015, 11, 30)), "rows scored")
    export()
    print(build_dashboard())


if __name__ == "__main__":
    main()
