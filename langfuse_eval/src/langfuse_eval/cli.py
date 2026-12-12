"""Command-line interface for the langfuse_eval package.

Subcommands are implemented incrementally; each stub raises until its task
implements it.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any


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

    # --generation-only: the dataset holds generation items (rag-generation sync), not SIMXAI
    # cases, so the case scores (which need a DatasetCase) and the pass rate are left out.
    generation_only = bool(getattr(args, "generation_only", False))
    evaluators: list[Any] = []
    run_evaluators: list[Any] = []
    if not generation_only:
        evaluators.append(make_item_evaluator())
        run_evaluators.append(make_run_evaluator())
    try:
        if getattr(args, "simxai_judges", False):
            from langfuse_eval.simxai_protocol import make_simxai_protocol_evaluator

            evaluators.append(make_simxai_protocol_evaluator())
        if not generation_only:
            # Each XAI judge has its own flag; none runs unless asked for.
            if getattr(args, "groundedness_judge", False):
                evaluators.append(_groundedness_item_evaluator())
            if getattr(args, "completeness_judge", False):
                evaluators.append(_completeness_item_evaluator())
            if getattr(args, "self_correction_judge", False):
                evaluators.append(_self_correction_item_evaluator())
        if getattr(args, "generation", False) or getattr(args, "generation_ragas", False):
            from langfuse_eval.rag_generation.experiment import (
                make_generation_item_evaluator,
                make_generation_run_evaluator,
            )

            evaluators.append(make_generation_item_evaluator())
            run_evaluators.append(make_generation_run_evaluator())
        if getattr(args, "generation_ragas", False):
            from langfuse_eval.rag_generation.ragas_scores import (
                make_generation_ragas_item_evaluator,
            )

            evaluators.append(
                make_generation_ragas_item_evaluator(
                    reasons_path=_reasons_path(
                        "generation-ragas-" + datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
                    )
                )
            )
        outcomes = start_run(
            dataset_name=args.dataset,
            dataset_version=args.version,
            repeat=args.repeat,
            limit=args.limit,
            ids=args.ids.split(",") if args.ids else None,
            evaluators=evaluators,
            run_evaluators=run_evaluators,
            prompt_label=getattr(args, "prompt_label", None),
        )
    except (RuntimeError, ValueError) as exc:
        print(f"run failed: {exc}", file=sys.stderr)
        return 1
    for outcome in outcomes:
        print(f"experiment {outcome.name}: {outcome.experiment_url}")
        print(outcome.result.format())
    return 0


def _run_prompt_push(args: argparse.Namespace) -> int:
    from langfuse_eval.langfuse_client import get_client
    from langfuse_eval.prompt_versions import PromptPushError, push_prompt

    try:
        pushed = push_prompt(
            get_client(),
            Path(args.file),
            args.label,
            commit_message=args.message,
            allow_production=args.allow_production,
            name=args.name,
        )
    except (PromptPushError, RuntimeError, OSError) as exc:
        print(f"prompt-push failed: {exc}", file=sys.stderr)
        return 1
    print(
        f"created version {pushed.version} labelled {pushed.label!r}: "
        f"{pushed.characters} characters, {pushed.words} words (without the catalog)"
    )
    print(f"compare with: run --dataset <dataset> --prompt-label {pushed.label}")
    return 0


def _reasons_path(stamp: str) -> Any:
    from langfuse_eval.judge_inprocess import default_reasons_path

    return default_reasons_path(stamp)


def _completeness_item_evaluator() -> Any:
    from langfuse_eval.completeness import make_completeness_item_evaluator

    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return make_completeness_item_evaluator(reasons_path=_reasons_path("completeness-" + stamp))


def _self_correction_item_evaluator() -> Any:
    from langfuse_eval.self_correction import make_self_correction_item_evaluator

    # Emits nothing for scenarios without a prefill; the judge is built on first use.
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return make_self_correction_item_evaluator(reasons_path=_reasons_path("selfcorr-" + stamp))


def _groundedness_item_evaluator() -> Any:
    import os

    from langfuse_eval.gallery_judges import llm_settings_from_env
    from langfuse_eval.gallery_xai import make_xai_gallery_evaluator
    from langfuse_eval.judge_inprocess import (
        DEFAULT_MODEL,
        load_model_catalog,
        load_tool_descriptions,
        render_model_catalog,
    )

    base_url, api_key = llm_settings_from_env()
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return make_xai_gallery_evaluator(
        model=os.environ.get("JUDGE_INPROC_MODEL", "").strip() or DEFAULT_MODEL,
        base_url=base_url,
        api_key=api_key,
        tool_descriptions=load_tool_descriptions(),
        model_catalog=render_model_catalog([], load_model_catalog()),
        reasons_path=_reasons_path("groundedness-" + stamp),
    )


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
    from langfuse_eval.snapshot import SNAPSHOT_DIR, export_latest, export_run

    if args.runs:
        # One file per run into the --out directory, for offline re-judging later.
        out_dir = args.out or SNAPSHOT_DIR
        try:
            client = get_client()
            for run_name in [r.strip() for r in args.runs.split(",") if r.strip()]:
                snap = export_run(client, run_name, out_dir / f"{run_name}.json")
                print(f"run {run_name} -> {out_dir}: {len(snap['cases'])} cases")
                if snap["no_transcript"]:
                    print(f"warning: no transcript: {snap['no_transcript']}")
        except RuntimeError as exc:
            print(f"snapshot failed: {exc}", file=sys.stderr)
            return 1
        return 0
    out = args.out or SNAPSHOT_DIR / f"{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}.json"
    try:
        snap = export_latest(get_client(), args.suites, out, days=args.days)
    except RuntimeError as exc:
        print(f"snapshot failed: {exc}", file=sys.stderr)
        return 1
    print(f"snapshot -> {out}: {len(snap['cases'])} cases, missing {snap['missing']}")
    if snap["no_transcript"]:
        print(
            f"warning: {len(snap['no_transcript'])} case(s) have no transcript and cannot be "
            f"re-judged: {snap['no_transcript']}"
        )
    return 0


REJUDGE_JUDGES = ("code", "groundedness", "completeness", "self_correction")
REJUDGE_DEFAULT_JUDGES = "groundedness,completeness,self_correction"


def _rejudge_evaluators(names: Sequence[str], stamp: str) -> dict[str, Any]:
    """Evaluator callables for the chosen scorers, built like the ones ``run`` uses."""
    evaluators: dict[str, Any] = {}
    if "code" in names:
        from langfuse_eval.rejudge import with_scenario_file_fallback
        from langfuse_eval.run_evaluators import make_item_evaluator

        evaluators["code"] = with_scenario_file_fallback(make_item_evaluator())
    if "groundedness" in names:
        evaluators["groundedness"] = _groundedness_item_evaluator()
    if "completeness" in names:
        evaluators["completeness"] = _completeness_item_evaluator()
    if "self_correction" in names:
        from langfuse_eval.self_correction import make_self_correction_item_evaluator

        evaluators["self_correction"] = make_self_correction_item_evaluator(
            reasons_path=_reasons_path("rejudge-selfcorr-" + stamp)
        )
    return evaluators


def _run_rejudge(args: argparse.Namespace) -> int:
    import json
    import os

    from langfuse_eval.judge_inprocess import DEFAULT_MODEL, JUDGES_DIR
    from langfuse_eval.rejudge import format_agreement, load_snapshot, rejudge
    from langfuse_eval.report import rubric_hashes
    from langfuse_eval.snapshot import SNAPSHOT_DIR

    names = [name.strip() for name in args.judges.split(",") if name.strip()]
    unknown = [name for name in names if name not in REJUDGE_JUDGES]
    if unknown:
        print(
            f"rejudge failed: unknown judge(s) {unknown}; choose from {REJUDGE_JUDGES}",
            file=sys.stderr,
        )
        return 1
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    try:
        snapshot = load_snapshot(args.snapshot)
        evaluators = _rejudge_evaluators(names, stamp)
        result = rejudge(
            snapshot,
            evaluators,
            ids=args.ids.split(",") if args.ids else None,
            repeat=args.repeat,
            workers=args.workers,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"rejudge failed: {exc}", file=sys.stderr)
        return 1
    result["snapshot"] = args.snapshot.name
    result["judge_model"] = os.environ.get("JUDGE_INPROC_MODEL", "").strip() or DEFAULT_MODEL
    result["rubric_hashes"] = rubric_hashes(JUDGES_DIR)
    out = args.out or SNAPSHOT_DIR / f"rejudge-{stamp}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str), "utf-8")
    print(f"rejudge -> {out}: {len(result['cases'])} scored, {len(result['skipped'])} skipped")
    for line in format_agreement(result["agreement"]):
        print(line)
    for item_id, reason in result["skipped"].items():
        print(f"skipped {item_id}: {reason}")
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

    if "self_correction" in hard_scores:
        _print_self_correction_split(verdicts_by_model, Path(args.scenarios))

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


def _run_simxai_protocol(args: argparse.Namespace) -> int:
    import asyncio
    import json
    import os

    from langfuse_eval.simxai_protocol import (
        ALL_ASPECTS,
        JudgeConfig,
        SimXAIJudgeClient,
        evaluate_live,
        evaluate_offline,
        load_offline_records,
        load_protocol_dataset,
    )

    aspects = ALL_ASPECTS if "all" in args.aspects else tuple(dict.fromkeys(args.aspects))
    needs_judge = bool({"faithfulness", "contextualization"} & set(aspects))
    judge: SimXAIJudgeClient | None = None
    try:
        if needs_judge:
            config = JudgeConfig.from_env(
                model=args.judge_model,
                base_url=args.judge_base_url,
                api_key=args.judge_api_key,
            )
            judge = SimXAIJudgeClient(config)

        if args.mode == "offline":
            input_path = (
                Path(args.input)
                if args.input
                else Path(args.data_dir) / "dialogue" / "human_label_context_faithfulness.csv"
            )
            records = load_offline_records(input_path)
            if args.limit is not None:
                records = records[: args.limit]
            report = evaluate_offline(
                records,
                aspects=aspects,
                judge=judge,
                level=args.level,
            )
        else:
            from langgraph_sdk import get_client as get_langgraph_client

            from langfuse_eval.api_client import FastApiClient, RunnerClient

            dialogues = load_protocol_dataset(
                args.level,
                data_dir=Path(args.data_dir),
                limit=args.limit,
                parsing_only=(set(aspects) == {"parsing"}),
            )
            api_url = args.api_url or os.environ.get("SIMXAI_API_URL", "http://localhost:8001")
            graph_url = args.graph_url or os.environ.get(
                "SIMXAI_LANGGRAPH_URL", "http://localhost:8123"
            )

            async def _run_live() -> Any:
                client = RunnerClient(
                    api=FastApiClient(base_url=api_url),
                    graph=get_langgraph_client(url=graph_url),
                )
                try:
                    return await evaluate_live(dialogues, api=client, aspects=aspects, judge=judge)
                finally:
                    await client.aclose()

            report = asyncio.run(_run_live())
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"simxai-protocol failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(report.summary, indent=2, ensure_ascii=False))
    if args.out:
        summary_path, csv_path = report.write(Path(args.out))
        print(f"wrote {summary_path} and {csv_path}")
    return 0


def _print_self_correction_split(
    verdicts_by_model: Mapping[str, Mapping[str, str]], scenarios_dir: Path
) -> None:
    """pass^k per model for ``correct`` and ``hold`` cases separately."""
    from langfuse_eval.push import load_cases
    from langfuse_eval.report import split_by_group

    directions = {
        case.id: case.expected_output.self_correction.expected
        for case in load_cases(scenarios_dir)
        if case.expected_output.self_correction is not None
    }
    print()
    for model, groups in split_by_group(verdicts_by_model, directions).items():
        parts = ", ".join(f"{group} {passed}/{total}" for group, (passed, total) in groups.items())
        print(f"{model}: self_correction by direction: {parts}")
    print(
        "note: groundedness_langfuse on these cases is affected by the planted prefill (noise from "
        "the test scenario, not worse agent behaviour); read it as a side signal."
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="simxai-langfuse-eval",
        description="Push SIMXAI scenarios as Langfuse dataset items and run the evaluation.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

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
        "--simxai-judges",
        action="store_true",
        help=(
            "Also run the SimXAI paper protocol LLM judges (simxai_faithfulness, "
            "simxai_context_relevance, simxai_contextual_coherence) in-process. "
            "Needs LLM_BASE_URL and LLM_API_KEY."
        ),
    )
    run.add_argument(
        "--groundedness-judge",
        action="store_true",
        help=(
            "Also score groundedness_langfuse (the Langfuse gallery Answer Groundedness template, "
            "per turn against the tool results, then the mean). Needs LLM_BASE_URL and "
            "LLM_API_KEY; JUDGE_INPROC_MODEL overrides the model (default deepseek-v4-pro)."
        ),
    )
    run.add_argument(
        "--completeness-judge",
        action="store_true",
        help=(
            "Also score completeness: per turn, the fraction of the user's asks the reply "
            "covers (judges/completeness.md), then the mean. Same credentials and model "
            "setting as --groundedness-judge."
        ),
    )
    run.add_argument(
        "--self-correction-judge",
        action="store_true",
        help=(
            "Also score self_correction on prefill scenarios (does the live reply fix or hold "
            "against a planted claim). Same credentials and model setting as the others."
        ),
    )
    run.add_argument(
        "--generation",
        action="store_true",
        help=(
            "Also score document-answer generation (#256) deterministically: citation precision "
            "and recall, abstention, tool decision, document-vs-model confusion. No judge model."
        ),
    )
    run.add_argument(
        "--generation-ragas",
        action="store_true",
        help=(
            "Implies --generation. Also run RAGAS on the retrieved passages: groundedness, "
            "context precision and recall. Needs the ragas extra, LLM_BASE_URL and LLM_API_KEY."
        ),
    )
    run.add_argument(
        "--generation-only",
        action="store_true",
        help=(
            "For the generation dataset (rag-generation sync): skip the SIMXAI case scores and "
            "the pass rate, which need a SIMXAI case."
        ),
    )
    run.add_argument(
        "--prompt-label",
        default=None,
        help=(
            "Run the agent with this Langfuse label of its system prompt (see prompt-push) "
            "instead of production. The label goes into the run name (model@label), so report "
            "compares the prompts side by side. A missing label fails the run."
        ),
    )
    run.set_defaults(handler=_run_run)

    prompt_push = subparsers.add_parser(
        "prompt-push",
        help="Create a labelled version of the agent's system prompt in Langfuse.",
    )
    prompt_push.add_argument("file", help="Markdown/text file holding the prompt.")
    prompt_push.add_argument("--label", required=True, help="Label to give the new version.")
    prompt_push.add_argument(
        "--name",
        default="simxai-system-prompt",
        help=(
            "Langfuse prompt name. The default is the agent's system prompt; give another name "
            "to create a separate prompt (the agent reads it with SYSTEM_PROMPT_NAME)."
        ),
    )
    prompt_push.add_argument("--message", default=None, help="Commit message for the version.")
    prompt_push.add_argument(
        "--allow-production",
        action="store_true",
        help="Allow the label 'production', which changes the live prompt.",
    )
    prompt_push.set_defaults(handler=_run_prompt_push)

    from langfuse_eval.rag_generation.questions import (
        FIXTURE_QUESTIONS as FIXTURE_GENERATION_QUESTIONS,
    )

    rag_gen = subparsers.add_parser(
        "rag-generation",
        help="Generation evaluation (#256): sync the question file as a Langfuse dataset.",
        description=(
            "Run it with: run --dataset simxai/rag-generation --generation-only --generation "
            "[--generation-ragas]. The documents must be ingested as global documents first "
            "(see langfuse_eval/AGENTS.md)."
        ),
    )
    rag_gen_commands = rag_gen.add_subparsers(dest="rag_generation_command", required=True)
    rag_gen_sync = rag_gen_commands.add_parser(
        "sync", help="Upsert the generation question file as simxai/rag-generation."
    )
    rag_gen_sync.add_argument("--questions", type=Path, default=FIXTURE_GENERATION_QUESTIONS)
    rag_gen_sync.set_defaults(handler=_run_rag_generation_sync)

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
        "--scenarios",
        default="langfuse_eval/scenarios",
        help="Scenario directory; read to split self_correction by expected direction.",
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
    snapshot.add_argument(
        "--out", type=Path, default=None, help="Output file (a directory with --runs)."
    )
    snapshot.add_argument(
        "--runs",
        default="",
        help="Comma-separated experiment run names: export each whole run to <out>/<run>.json.",
    )
    snapshot.add_argument("--suites", type=Path, default=Path("langfuse_eval/suites"))
    snapshot.add_argument("--days", type=int, default=30, help="How far back to look for runs.")
    snapshot.set_defaults(handler=_run_snapshot)

    simxai_proto = subparsers.add_parser(
        "simxai-protocol",
        help=(
            "Run the SimXAI paper evaluation protocol (single-turn, multi-turn, dialogue; "
            "parsing, faithfulness, contextualization) in live or offline mode."
        ),
    )
    simxai_proto.add_argument(
        "--mode",
        choices=("live", "offline"),
        default="live",
        help="Run against the live SIMXAI agent or score an offline CSV/JSON log.",
    )
    simxai_proto.add_argument(
        "--level",
        choices=("single-turn", "multi-turn", "dialogue", "all"),
        default="all",
        help="Protocol evaluation level to run (live mode) or tag (offline mode).",
    )
    simxai_proto.add_argument(
        "--aspects",
        nargs="+",
        choices=("parsing", "faithfulness", "contextualization", "all"),
        default=["all"],
        help="Evaluation aspects to compute.",
    )
    simxai_proto.add_argument(
        "--data-dir",
        type=Path,
        default=Path("langfuse_eval/simxai_protocol_data"),
        help="Directory holding the vendored SimXAI protocol datasets.",
    )
    simxai_proto.add_argument(
        "--input",
        type=Path,
        default=None,
        help=(
            "Offline mode: CSV/JSON file to evaluate "
            "(defaults to human_label_context_faithfulness.csv)."
        ),
    )
    simxai_proto.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Cap the number of dialogues (live) or rows (offline) for quick runs.",
    )
    simxai_proto.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output directory for summary.json and results.csv.",
    )
    simxai_proto.add_argument("--api-url", default=None, help="Override SIMXAI_API_URL.")
    simxai_proto.add_argument("--graph-url", default=None, help="Override SIMXAI_LANGGRAPH_URL.")
    simxai_proto.add_argument("--judge-model", default=None, help="Override JUDGE_INPROC_MODEL.")
    simxai_proto.add_argument("--judge-base-url", default=None, help="Override LLM_BASE_URL.")
    simxai_proto.add_argument("--judge-api-key", default=None, help="Override LLM_API_KEY.")
    simxai_proto.set_defaults(handler=_run_simxai_protocol)

    rejudge = subparsers.add_parser(
        "rejudge",
        help="Score the stored runs of a snapshot again, without running the agent.",
        description=(
            "Reads a snapshot file, runs the chosen scorers on each stored transcript and "
            "writes the new scores to a local file. Nothing is written to Langfuse. "
            "LLM judges need LLM_BASE_URL and LLM_API_KEY; JUDGE_INPROC_MODEL sets the model."
        ),
    )
    rejudge.add_argument("--snapshot", type=Path, required=True, help="Snapshot JSON file.")
    rejudge.add_argument(
        "--judges",
        default=REJUDGE_DEFAULT_JUDGES,
        help=f"Comma-separated scorers from {', '.join(REJUDGE_JUDGES)}. "
        f"Default: {REJUDGE_DEFAULT_JUDGES}.",
    )
    rejudge.add_argument("--ids", default=None, help="Comma-separated scenario ids only.")
    rejudge.add_argument(
        "--repeat", type=int, default=1, help="Call each scorer N times per case (judge variance)."
    )
    rejudge.add_argument("--workers", type=int, default=4, help="Cases scored in parallel.")
    rejudge.add_argument("--out", type=Path, default=None, help="Output file.")
    rejudge.set_defaults(handler=_run_rejudge)

    rag = subparsers.add_parser(
        "rag-retrieval",
        help="Retrieval evaluation without an agent: sync questions, ingest, run, report.",
        description=(
            "Gold is page and section spans. sync upserts the question file as the Langfuse "
            "dataset simxai/rag-retrieval; ingest stores a corpus under one eval scope (a "
            "configuration); run scores one configuration as a Langfuse experiment; report "
            "renders runs as Markdown and compares two runs. Needs LANGFUSE_* and RAG_* "
            "settings in the environment and RAG_DATABASE_URL for ingest and run."
        ),
    )
    rag_commands = rag.add_subparsers(dest="rag_command", required=True)

    from langfuse_eval.rag_retrieval.experiment import RERANKERS, RETRIEVERS
    from langfuse_eval.rag_retrieval.questions import DATASET_NAME, FIXTURE_QUESTIONS

    rag_sync = rag_commands.add_parser("sync", help="Upsert the question file as a dataset.")
    rag_sync.add_argument("--questions", type=Path, default=FIXTURE_QUESTIONS)
    rag_sync.add_argument(
        "--dataset", default=DATASET_NAME, help="Langfuse dataset (default simxai/rag-retrieval)."
    )
    rag_sync.set_defaults(handler=_run_rag_sync)

    rag_ingest = rag_commands.add_parser(
        "ingest", help="Ingest a corpus directory under one eval scope (reuses stored markdown)."
    )
    rag_ingest.add_argument("directory", type=Path)
    rag_ingest.add_argument("--scope", required=True, help="Eval scope, e.g. eval-text-structure.")
    rag_ingest.add_argument("--parser", required=True, choices=["vlm", "pdfplumber", "text"])
    rag_ingest.add_argument("--chunker", required=True, choices=["fixed", "structure", "contextual"])
    rag_ingest.add_argument("--manifest", type=Path, default=None, help="Default: results dir.")
    rag_ingest.set_defaults(handler=_run_rag_ingest)

    rag_run = rag_commands.add_parser(
        "run", help="Run one retrieval configuration as an experiment."
    )
    rag_run.add_argument("--scope", required=True, help="Eval scope the corpus was ingested under.")
    rag_run.add_argument("--retriever", default="dense", choices=RETRIEVERS)
    rag_run.add_argument("--reranker", default="none", choices=RERANKERS)
    rag_run.add_argument("--top-k", type=int, default=10)
    rag_run.add_argument("--questions", type=Path, default=FIXTURE_QUESTIONS)
    rag_run.add_argument(
        "--dataset", default=DATASET_NAME, help="Langfuse dataset (default simxai/rag-retrieval)."
    )
    rag_run.add_argument(
        "--manifest", type=Path, default=None, help="Ingest manifest of the scope."
    )
    rag_run.add_argument("--backend-python", default=None, help="Interpreter for the backend.")
    rag_run.set_defaults(handler=_run_rag_run)

    rag_report = rag_commands.add_parser(
        "report", help="Markdown tables for a run set; two runs also get a paired comparison."
    )
    rag_report.add_argument("--runs", required=True, help="Comma-separated experiment names.")
    rag_report.add_argument("--questions", type=Path, default=FIXTURE_QUESTIONS)
    rag_report.add_argument("--export", choices=["md"], default="md")
    rag_report.add_argument("--out", type=Path, default=None, help="Write to a file, not stdout.")
    rag_report.add_argument(
        "--verified-only",
        action="store_true",
        help="Sensitivity subset: only questions with verified: true (LLM-checked, not human).",
    )
    rag_report.set_defaults(handler=_run_rag_report)

    rag_fetch = rag_commands.add_parser(
        "fetch-corpus",
        help="Download the corpus PDFs (arXiv) and copy the local one; check sha256.",
    )
    rag_fetch.add_argument("--dir", type=Path, default=None, help="Default: corpus-pdf/ (ignored).")
    rag_fetch.add_argument(
        "--local-dir", type=Path, default=None, help="Directory holding the non-public PDF."
    )
    rag_fetch.add_argument(
        "--record", action="store_true", help="Write the sha256 of entries that have none pinned."
    )
    rag_fetch.set_defaults(handler=_run_rag_fetch_corpus)

    rag_draft = rag_commands.add_parser(
        "draft-questions",
        help="LLM drafts question candidates per page window (raw, unchecked) to a JSON file.",
    )
    rag_draft.add_argument("--markdown-dir", type=Path, default=None, help="Exported corpus.")
    rag_draft.add_argument("--out", type=Path, default=None, help="Default: results dir.")
    rag_draft.add_argument("--workers", type=int, default=4)
    rag_passes = rag_draft.add_mutually_exclusive_group()
    rag_passes.add_argument(
        "--pass-two",
        action="store_true",
        help="Targeted second pass: fewer factual and multi_section, more table, unanswerable and "
        "cross_document. Default output candidates-pass2.json.",
    )
    rag_passes.add_argument(
        "--pass-three",
        action="store_true",
        help="Unanswerable questions only, no pairs, naming entities the corpus lacks. "
        "Default output candidates-pass3.json.",
    )
    rag_draft.set_defaults(handler=_run_rag_draft_questions)

    rag_build = rag_commands.add_parser(
        "build-questions",
        help="Validate drafts (gold from code), select by type share and write questions.yaml.",
    )
    rag_build.add_argument("--markdown-dir", type=Path, default=None)
    rag_build.add_argument(
        "--drafts", type=Path, nargs="+", default=None, help="Draft files (default: all found)."
    )
    rag_build.add_argument("--out", type=Path, default=None, help="Default: questions.yaml.")
    rag_build.add_argument("--no-closed-book", action="store_true", help="Skip the LLM check.")
    rag_build.set_defaults(handler=_run_rag_build_questions)

    rag_sheet = rag_commands.add_parser(
        "verify-sheet", help="Write the human verification sheet (40 questions, seeded)."
    )
    rag_sheet.add_argument("--questions", type=Path, default=None)
    rag_sheet.add_argument("--out", type=Path, default=None)
    rag_sheet.set_defaults(handler=_run_rag_verify_sheet)

    rag_apply = rag_commands.add_parser(
        "verify-apply", help="Read a filled verification sheet into verified flags."
    )
    rag_apply.add_argument("sheet", type=Path)
    rag_apply.add_argument("--questions", type=Path, default=None)
    rag_apply.set_defaults(handler=_run_rag_verify_apply)

    from langfuse_eval.rag_retrieval.agent_run import EVAL_SCOPE

    agent_run = rag_commands.add_parser(
        "agent-run",
        help="Run the real agent on the answerable questions and log every document search.",
        description=(
            "Drives the backend agent graph in a subprocess (cwd backend/, RAG on, scope "
            "eval-vlm-structure, hybrid, no reranker, top 10). Needs RAG_DATABASE_URL, "
            "LLM_BASE_URL, "
            "LLM_API_KEY and AGENT_MODEL in the environment. Resumes from --out. With "
            "--single-query it writes the baseline log instead (no agent)."
        ),
    )
    agent_run.add_argument("--questions", type=Path, required=True)
    agent_run.add_argument("--scope", default=EVAL_SCOPE)
    agent_run.add_argument("--out", type=Path, default=None, help="JSONL log (git-ignored).")
    agent_run.add_argument("--limit", type=int, default=None, help="First N answerable questions.")
    agent_run.add_argument("--timeout-s", type=float, default=300.0)
    agent_run.add_argument(
        "--single-query", action="store_true", help="Baseline: one query per question, no agent."
    )
    agent_run.add_argument("--backend-python", default=None, help="Interpreter for the backend.")
    agent_run.set_defaults(handler=_run_agent_run)

    agent_report = rag_commands.add_parser(
        "agent-report",
        help="Results table of the agent log against the single-query baseline (Markdown).",
    )
    agent_report.add_argument("--agent", type=Path, required=True)
    agent_report.add_argument("--baseline", type=Path, required=True)
    agent_report.add_argument("--questions", type=Path, required=True)
    agent_report.add_argument("--out", type=Path, default=None)
    agent_report.set_defaults(handler=_run_agent_report)

    from langfuse_eval.rag_retrieval.mmdocrag import BUDGET_SECONDS, MAX_QUESTIONS, SAMPLE_SEED

    mmdoc = subparsers.add_parser(
        "mmdocrag",
        help="MMDocRAG public benchmark (issue #260): fetch the pinned files, draw the sample.",
        description=(
            "fetch downloads the QA file and the PDF archive into rag_retrieval/mmdocrag-data/raw "
            "(git-ignored, sha256 pinned). sample draws the seeded, page-budgeted question sample, "
            "extracts only the PDFs it needs, writes questions.yaml and sample.json, and prints "
            "the VLM cost estimate. The ingest and the runs are the rag-retrieval commands."
        ),
    )
    mmdoc_commands = mmdoc.add_subparsers(dest="mmdocrag_command", required=True)
    mmdoc_fetch = mmdoc_commands.add_parser("fetch", help="Download the pinned benchmark files.")
    mmdoc_fetch.add_argument("--data-dir", type=Path, default=None, help="Default: git-ignored.")
    mmdoc_fetch.set_defaults(handler=_run_mmdocrag_fetch)
    mmdoc_sample = mmdoc_commands.add_parser(
        "sample", help="Draw the seeded sample under the VLM page budget."
    )
    mmdoc_sample.add_argument("--seed", type=int, default=SAMPLE_SEED)
    mmdoc_sample.add_argument("--max-questions", type=int, default=MAX_QUESTIONS)
    mmdoc_sample.add_argument("--budget-minutes", type=float, default=BUDGET_SECONDS / 60)
    mmdoc_sample.add_argument("--data-dir", type=Path, default=None, help="Default: git-ignored.")
    mmdoc_sample.set_defaults(handler=_run_mmdocrag_sample)

    from langfuse_eval.rag_generation.mmdocrag import DATASET_NAME as MMDOC_GENERATION_DATASET
    from langfuse_eval.rag_retrieval.mmdocrag import DATA_DIR as MMDOC_DATA_DIR

    mmdoc_gen = subparsers.add_parser(
        "mmdocrag-generation",
        help="MMDocRAG generation scores (issue #260, phase B): sync, run, report.",
        description=(
            f"sync writes the dataset {MMDOC_GENERATION_DATASET}. run scores the agent turns "
            "that `rag-retrieval agent-run` recorded (one Langfuse experiment per batch; Langfuse "
            "gallery templates Check Correctness, Check Answer Groundedness and Check Answer "
            "Relevance "
            "run in-process with JUDGE_INPROC_MODEL; no evaluation rule). report renders the "
            "Markdown table from the item rows of run."
        ),
    )
    mmdoc_gen_commands = mmdoc_gen.add_subparsers(dest="mmdocrag_generation_command", required=True)
    mmdoc_gen_sync = mmdoc_gen_commands.add_parser(
        "sync", help="Upsert the MMDocRAG questions (with gold answers) as the generation dataset."
    )
    mmdoc_gen_sync.add_argument("--questions", type=Path, default=MMDOC_DATA_DIR / "questions.yaml")
    mmdoc_gen_sync.set_defaults(handler=_run_mmdocrag_generation_sync)
    mmdoc_gen_run = mmdoc_gen_commands.add_parser(
        "run", help="Score the recorded agent turns in Langfuse and write the item rows."
    )
    mmdoc_gen_run.add_argument("--questions", type=Path, default=MMDOC_DATA_DIR / "questions.yaml")
    mmdoc_gen_run.add_argument(
        "--agent-log", type=Path, required=True, help="JSONL written by rag-retrieval agent-run."
    )
    mmdoc_gen_run.add_argument("--out", type=Path, default=None, help="Item rows (git-ignored).")
    mmdoc_gen_run.add_argument("--stamp", default=None, help="Run name suffix; default UTC now.")
    mmdoc_gen_run.add_argument(
        "--per-type",
        type=int,
        default=None,
        help="Score a seeded subset: this many questions per type (all if a type has fewer).",
    )
    mmdoc_gen_run.add_argument("--seed", type=int, default=260, help="Seed for --per-type.")
    mmdoc_gen_run.add_argument(
        "--batch-size", type=int, default=1, help="Questions per experiment and per append."
    )
    mmdoc_gen_run.add_argument(
        "--goal-accuracy",
        action="store_true",
        help="Also run RAGAS goal accuracy (off by default; one more judge call per question).",
    )
    mmdoc_gen_run.set_defaults(handler=_run_mmdocrag_generation_run)
    mmdoc_gen_report = mmdoc_gen_commands.add_parser(
        "report", help="Render the Markdown table (mean and 95% bootstrap CI, by type, costs)."
    )
    mmdoc_gen_report.add_argument("--items", type=Path, default=None)
    mmdoc_gen_report.add_argument(
        "--questions", type=Path, default=MMDOC_DATA_DIR / "questions.yaml"
    )
    mmdoc_gen_report.add_argument("--out", type=Path, default=None)
    mmdoc_gen_report.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed of the run's --per-type subset (for the header).",
    )
    mmdoc_gen_report.add_argument(
        "--compare-items",
        type=Path,
        default=None,
        help="Items of the other judge's run; adds a side-by-side on the shared questions.",
    )
    mmdoc_gen_report.add_argument(
        "--compare-label",
        default="deepseek-v4.1-flash",
        help="Name of the judge that scored --compare-items.",
    )
    mmdoc_gen_report.set_defaults(handler=_run_mmdocrag_generation_report)

    return parser


def _run_rag_generation_sync(args: argparse.Namespace) -> int:
    from langfuse_eval.langfuse_client import get_client
    from langfuse_eval.rag_generation.questions import DATASET_NAME, load_questions, sync_dataset

    try:
        questions = load_questions(args.questions)
        client = get_client()
        count = sync_dataset(client, questions)
        client.flush()
    except (RuntimeError, ValueError) as exc:
        print(f"rag-generation sync failed: {exc}", file=sys.stderr)
        return 1
    print(f"synced {count} questions from {args.questions} into {DATASET_NAME}")
    return 0


def _mmdoc_generation_dir() -> Path:
    from langfuse_eval.rag_retrieval.questions import PACKAGE_ROOT

    return PACKAGE_ROOT / "results" / "rag_retrieval"


def _run_mmdocrag_generation_sync(args: argparse.Namespace) -> int:
    from langfuse_eval.langfuse_client import get_client
    from langfuse_eval.rag_generation.mmdocrag import DATASET_NAME, sync_dataset
    from langfuse_eval.rag_retrieval.questions import load_questions

    try:
        questions = load_questions(args.questions)
        client = get_client()
        count = sync_dataset(client, questions)
        client.flush()
    except (RuntimeError, ValueError) as exc:
        print(f"mmdocrag-generation sync failed: {exc}", file=sys.stderr)
        return 1
    print(f"synced {count} questions from {args.questions} into {DATASET_NAME}")
    return 0


def _run_mmdocrag_generation_run(args: argparse.Namespace) -> int:
    import os

    from langfuse_eval.gallery_judges import llm_settings_from_env
    from langfuse_eval.langfuse_client import get_client
    from langfuse_eval.rag_generation.mmdocrag import stratified_ids
    from langfuse_eval.rag_generation.mmdocrag_run import read_agent_log, run_generation
    from langfuse_eval.rag_retrieval.questions import load_questions

    judge = os.environ.get("JUDGE_INPROC_MODEL", "").strip()
    if not judge:
        print(
            "mmdocrag-generation run needs JUDGE_INPROC_MODEL (deepseek-v4-pro for phase B)",
            file=sys.stderr,
        )
        return 1
    try:
        base_url, api_key = llm_settings_from_env()
    except RuntimeError as exc:
        print(f"mmdocrag-generation run failed: {exc}", file=sys.stderr)
        return 1
    questions = load_questions(args.questions)
    if args.per_type is not None:
        picked = set(stratified_ids(questions, args.per_type, seed=args.seed))
        questions = [question for question in questions if question.id in picked]
        print(
            f"subset: {len(questions)} questions (seed {args.seed}): "
            + ", ".join(question.id for question in questions)
        )
    stamp = args.stamp or datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    out = args.out or _mmdoc_generation_dir() / "mmdocrag-generation-items.jsonl"
    reasons = _mmdoc_generation_dir() / f"mmdocrag-generation-reasons-{stamp}.jsonl"
    try:
        summary = run_generation(
            client=get_client(),
            questions=questions,
            records=read_agent_log(args.agent_log),
            run_name=f"mmdocrag-generation__{stamp}",
            reasons_path=reasons,
            out_path=out,
            judge_model=judge,
            base_url=base_url,
            api_key=api_key,
            batch_size=args.batch_size,
            include_goal=args.goal_accuracy,
        )
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"mmdocrag-generation run failed: {exc}", file=sys.stderr)
        return 1
    print(f"mmdocrag-generation run {summary}")
    return 0


def _run_mmdocrag_generation_report(args: argparse.Namespace) -> int:
    import json
    import os

    from langfuse_eval.rag_generation.mmdocrag import render_comparison, render_report
    from langfuse_eval.rag_retrieval.questions import PACKAGE_ROOT, load_questions

    def read_items(path: Path) -> list[dict]:
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    judge = os.environ.get("JUDGE_INPROC_MODEL", "").strip() or "(JUDGE_INPROC_MODEL unset)"
    items_path = args.items or _mmdoc_generation_dir() / "mmdocrag-generation-items.jsonl"
    items = read_items(items_path)
    text = render_report(
        items,
        judge_model=judge,
        agent_model=os.environ.get("AGENT_MODEL", "").strip(),
        total_questions=len(load_questions(args.questions)),
        subset_seed=args.seed,
    )
    if args.compare_items is not None:
        text += "\n" + render_comparison(
            read_items(args.compare_items),
            items,
            flash_label=args.compare_label,
            pro_label=judge,
        )
    out = args.out or PACKAGE_ROOT / "rag_retrieval" / "mmdocrag_generation_results.md"
    out.write_text(text, encoding="utf-8")
    print(f"report -> {out}")
    return 0


def _rag_manifest_path(scope: str) -> Path:
    from langfuse_eval.rag_retrieval.questions import PACKAGE_ROOT

    return PACKAGE_ROOT / "results" / "rag_retrieval" / f"ingest-{scope}.json"


def _run_rag_sync(args: argparse.Namespace) -> int:
    from langfuse_eval.langfuse_client import get_client
    from langfuse_eval.rag_retrieval.experiment import sync_dataset
    from langfuse_eval.rag_retrieval.questions import load_questions

    try:
        questions = load_questions(args.questions)
        client = get_client()
        count = sync_dataset(client, questions, dataset_name=args.dataset)
        client.flush()
    except (RuntimeError, ValueError) as exc:
        print(f"rag-retrieval sync failed: {exc}", file=sys.stderr)
        return 1
    print(f"synced {count} questions from {args.questions} into {args.dataset}")
    return 0


def _run_mmdocrag_fetch(args: argparse.Namespace) -> int:
    import httpx

    from langfuse_eval.rag_retrieval.mmdocrag import (
        DATA_DIR,
        PDF_ARCHIVE,
        QA_FILE,
        MMDocFormatError,
        fetch_file,
    )

    raw = (args.data_dir or DATA_DIR) / "raw"
    try:
        for name in (QA_FILE, PDF_ARCHIVE):
            print(f"{name}: {fetch_file(name, raw)}")
    except (MMDocFormatError, OSError, httpx.HTTPError) as exc:
        print(f"mmdocrag fetch failed: {exc}", file=sys.stderr)
        return 1
    return 0


def _run_mmdocrag_sample(args: argparse.Namespace) -> int:
    import json
    import shutil

    from langfuse_eval.rag_retrieval.mmdocrag import (
        DATA_DIR,
        MIN_QUESTIONS,
        PDF_ARCHIVE,
        QA_FILE,
        SECONDS_PER_PAGE,
        MMDocFormatError,
        extract_pdfs,
        load_records,
        page_counter,
        question_entry,
        select_sample,
        write_questions,
    )

    data = args.data_dir or DATA_DIR
    raw = data / "raw"
    try:
        records = load_records(raw / QA_FILE)
        sample = select_sample(
            records,
            page_counter(raw / PDF_ARCHIVE),
            seed=args.seed,
            max_questions=args.max_questions,
            budget_seconds=args.budget_minutes * 60,
        )
        if not sample.records:
            raise MMDocFormatError("the budget admits no question")
        pdf_dir = data / "pdfs"
        if pdf_dir.exists():
            shutil.rmtree(pdf_dir)  # a stale PDF here would be ingested with the sample
        extract_pdfs(raw / PDF_ARCHIVE, [f"{name}.pdf" for name in sample.documents], pdf_dir)
        questions = write_questions(
            [question_entry(record) for record in sample.records], data / "questions.yaml"
        )
    except (ValueError, OSError) as exc:  # MMDocFormatError and pydantic errors are ValueErrors
        print(f"mmdocrag sample failed: {exc}", file=sys.stderr)
        return 1
    manifest = {
        "seed": args.seed,
        "max_questions": args.max_questions,
        "budget_minutes": args.budget_minutes,
        "seconds_per_page": round(SECONDS_PER_PAGE, 3),
        "questions": len(sample.records),
        "documents": dict(sample.page_counts),
        "pages": sample.pages,
        "estimate_minutes": round(sample.seconds / 60, 1),
    }
    (data / "sample.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"VLM estimate: {sample.pages} pages x {SECONDS_PER_PAGE:.2f} s/page = "
        f"{sample.seconds / 60:.1f} min (budget {args.budget_minutes:g} min)"
    )
    print(
        f"sample: {len(sample.records)} questions, {len(sample.documents)} documents, "
        f"seed {args.seed} -> {questions}"
    )
    if len(sample.records) < MIN_QUESTIONS:
        print(f"warning: fewer than {MIN_QUESTIONS} questions fit the budget", file=sys.stderr)
    return 0


def _run_rag_ingest(args: argparse.Namespace) -> int:
    from langfuse_eval.rag_retrieval.backend import ingest_corpus

    manifest = args.manifest or _rag_manifest_path(args.scope)
    code = ingest_corpus(
        directory=args.directory,
        scope=args.scope,
        parser=args.parser,
        chunker=args.chunker,
        manifest=manifest,
    )
    if code == 0:
        print(f"ingest manifest -> {manifest}")
    return code


def _run_rag_run(args: argparse.Namespace) -> int:
    import json

    from langfuse_eval.langfuse_client import get_client
    from langfuse_eval.rag_retrieval.experiment import RunConfig, run_experiment

    manifest_path = args.manifest or _rag_manifest_path(args.scope)
    manifest = None
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        print(f"warning: no ingest manifest at {manifest_path}; ingest statistics skipped")
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    try:
        config = RunConfig(
            scope=args.scope, retriever=args.retriever, reranker=args.reranker, top_k=args.top_k
        )
        name, result = run_experiment(
            client=get_client(),
            config=config,
            questions_path=args.questions,
            stamp=stamp,
            manifest=manifest,
            python=args.backend_python,
            dataset_name=args.dataset,
        )
    except (RuntimeError, ValueError) as exc:
        print(f"rag-retrieval run failed: {exc}", file=sys.stderr)
        return 1
    print(f"experiment {name}: {result.experiment_url}")
    # The SDK summary has emoji; a cp1252 console would crash on them after the scores are written.
    encoding = sys.stdout.encoding or "utf-8"
    print(result.format().encode(encoding, errors="replace").decode(encoding))
    return 0


def _run_rag_report(args: argparse.Namespace) -> int:
    from langfuse_eval.langfuse_client import get_client
    from langfuse_eval.rag_retrieval.questions import load_questions
    from langfuse_eval.rag_retrieval.report import (
        fetch_run_level,
        fetch_run_scores,
        markdown_report,
        restrict_to,
    )

    names = [name.strip() for name in args.runs.split(",") if name.strip()]
    if not names:
        print("rag-retrieval report needs at least one run name", file=sys.stderr)
        return 1
    questions = load_questions(args.questions)
    types = {question.id: question.type for question in questions}
    subset = None
    try:
        client = get_client()
        runs = {name: fetch_run_scores(client, name) for name in names}
        run_level = {name: fetch_run_level(client, name) for name in names}
    except (RuntimeError, ValueError) as exc:
        print(f"rag-retrieval report failed: {exc}", file=sys.stderr)
        return 1
    if args.verified_only:
        verified = {question.id for question in questions if question.verified}
        runs = restrict_to(runs, verified)
        subset = (
            f"Subset: the {len(verified)} verified questions only (checked against the PDFs by an "
            "LLM, not by a human). Run-level statistics are for the whole run."
        )
    text = markdown_report(runs, types=types, run_level=run_level, subset=subset)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"report -> {args.out}")
    else:
        print(text)
    return 0


def _agent_log_path(name: str) -> Path:
    from langfuse_eval.rag_retrieval.questions import PACKAGE_ROOT

    return PACKAGE_ROOT / "results" / "rag_retrieval" / name


def _run_agent_run(args: argparse.Namespace) -> int:
    import os

    from langfuse_eval.rag_retrieval.agent_run import (
        iter_questions,
        missing_env,
        run_agent,
        run_single_query,
    )
    from langfuse_eval.rag_retrieval.questions import load_questions

    questions = iter_questions(load_questions(args.questions), args.limit)
    missing = missing_env()
    if missing:
        print(f"agent-run needs these environment settings: {', '.join(missing)}")
        return 1
    if args.single_query:
        out = args.out or _agent_log_path("single-query-log.jsonl")
        counts = run_single_query(questions, out_path=out, base_env=dict(os.environ))
    else:
        out = args.out or _agent_log_path("agent-search-log.jsonl")
        try:
            counts = run_agent(
                questions,
                out_path=out,
                scope=args.scope,
                timeout_s=args.timeout_s,
                python=args.backend_python or sys.executable,
                base_env=dict(os.environ),
            )
        except RuntimeError as exc:
            print(f"agent-run failed: {exc}", file=sys.stderr)
            return 1
    print(f"log {out}: {len(questions)} questions, new records by status {counts}")
    return 0


def _run_agent_report(args: argparse.Namespace) -> int:
    import os

    from langfuse_eval.rag_retrieval.agent_report import render
    from langfuse_eval.rag_retrieval.agent_retrieval import summarise_rows
    from langfuse_eval.rag_retrieval.agent_run import EVAL_RAG_ENV, load_log
    from langfuse_eval.rag_retrieval.questions import PACKAGE_ROOT, load_questions

    questions = load_questions(args.questions)
    gold = {q.id: [g.to_span() for g in q.gold] for q in questions}
    types = {q.id: q.type for q in questions}
    verified = {q.id for q in questions if q.answerable and q.verified}
    runs = {"baseline": load_log(args.baseline), "agent": load_log(args.agent)}
    full = summarise_rows(runs, gold=gold, types=types)
    subset = summarise_rows(runs, gold=gold, types=types, only=verified)
    settings = {
        "Agent model": os.environ.get("AGENT_MODEL", "(AGENT_MODEL unset)"),
        "Document scope": "eval-vlm-structure (VLM parse, structure chunker, 11 papers)",
        "Retriever and reranker": (
            f"{EVAL_RAG_ENV['RAG_RETRIEVER']} / {EVAL_RAG_ENV['RAG_RERANKER']}"
        ),
        "Chunks per search (RAG_TOP_K)": EVAL_RAG_ENV["RAG_TOP_K"],
        "Tool token budget": "production default (RAG_TOOL_MAX_TOKENS, 1500)",
    }
    text = render(full=full, verified=subset, settings=settings)
    out = args.out or PACKAGE_ROOT / "rag_retrieval" / "agent_retrieval_results.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"report -> {out}")
    return 0


def _run_rag_fetch_corpus(args: argparse.Namespace) -> int:
    from langfuse_eval.rag_retrieval.corpus import (
        CorpusError,
        fetch_corpus,
        load_corpus,
        pending_hashes,
        record_hashes,
    )

    corpus = load_corpus()
    pdf_dir = args.dir or _corpus_pdf_dir()
    try:
        results = fetch_corpus(corpus, pdf_dir, local_dir=args.local_dir)
    except CorpusError as exc:
        print(f"fetch-corpus failed: {exc}", file=sys.stderr)
        return 1
    for result in results:
        print(f"{result.id:20s} {result.status:10s} {result.sha256}")
    if args.record:
        recorded = record_hashes(_corpus_yaml_path(), pending_hashes(results, corpus))
        print(f"recorded sha256 for: {', '.join(recorded) or 'none'}")
    return 0


def _rag_results_dir() -> Path:
    from langfuse_eval.rag_retrieval.questions import PACKAGE_ROOT

    return PACKAGE_ROOT / "results" / "rag_retrieval"


def _rag_questions_path() -> Path:
    from langfuse_eval.rag_retrieval.questions import PACKAGE_ROOT

    return PACKAGE_ROOT / "rag_retrieval" / "questions.yaml"


def _run_rag_draft_questions(args: argparse.Namespace) -> int:
    import json

    from langfuse_eval.rag_retrieval.corpus import load_corpus
    from langfuse_eval.rag_retrieval.curation import load_documents
    from langfuse_eval.rag_retrieval.drafting import (
        CROSS_PAIRS,
        PASS_TWO_PAIR_QUOTAS,
        PASS_TWO_QUOTAS,
        OpenAIChat,
        PairQuotas,
        Quotas,
        absent_entities,
        draft_all,
        pass_three_quotas,
    )

    markdown_dir = args.markdown_dir or _rag_results_dir() / "corpus-md"
    documents = load_documents(markdown_dir, load_corpus())
    chat = OpenAIChat.from_env()
    quotas, pair_quotas, pairs = Quotas(), PairQuotas(), CROSS_PAIRS
    default_name = "candidates.json"
    if args.pass_two:
        quotas, pair_quotas, default_name = (
            PASS_TWO_QUOTAS,
            PASS_TWO_PAIR_QUOTAS,
            "candidates-pass2.json",
        )
    if args.pass_three:
        corpus_text = "\n".join(document.text for document in documents.values())
        absent = absent_entities(corpus_text)
        print(f"{len(absent)} entity names offered that the corpus does not contain", flush=True)
        quotas, pairs, default_name = (
            pass_three_quotas(absent),
            (),
            "candidates-pass3.json",
        )
    drafts = draft_all(
        documents,
        pairs,
        chat=chat,
        quotas=quotas,
        pair_quotas=pair_quotas,
        workers=args.workers,
        log=lambda message: print(message, flush=True),
    )
    out = args.out or _rag_results_dir() / default_name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"drafted_by": chat.model, "drafts": drafts}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"{len(drafts)} raw drafts from {len(documents)} documents -> {out}")
    return 0


def _run_rag_build_questions(args: argparse.Namespace) -> int:
    import json
    from collections import Counter

    from langfuse_eval.rag_retrieval.corpus import load_corpus
    from langfuse_eval.rag_retrieval.curation import (
        assign_ids,
        load_documents,
        select_questions,
        validate_drafts,
        write_questions,
    )
    from langfuse_eval.rag_retrieval.drafting import OpenAIChat, closed_book_check
    from langfuse_eval.rag_retrieval.questions import load_questions

    results = _rag_results_dir()
    documents = load_documents(args.markdown_dir or results / "corpus-md", load_corpus())
    paths = args.drafts or sorted(results.glob("candidates*.json"))
    drafts: list[dict] = []
    drafted_by = ""
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        drafts.extend(data["drafts"])
        drafted_by = drafted_by or data["drafted_by"]
    chat = OpenAIChat.from_env()
    closed = None
    if not args.no_closed_book:
        closed = _closed_book_with_cache(
            closed_book_check(chat),
            [d["question"] for d in drafts if d.get("type") != "unanswerable"],
            results / "closed-book-cache.json",
        )
    accepted, rejected = validate_drafts(
        drafts, documents, drafted_by=drafted_by, closed_book=closed
    )
    picked, shortfall = select_questions(accepted)
    out = args.out or _rag_questions_path()
    # Ids and verified flags of questions already in the file are kept (existing ids are stable).
    existing = {q.question: q for q in load_questions(out)} if out.exists() else {}
    questions = assign_ids(picked, existing)
    write_questions(out, questions)
    reasons = Counter(
        " ".join(reason.split()[:4]) for item in rejected for reason in item["reasons"][:1]
    )
    report = {
        "raw_drafts": len(drafts),
        "draft_files": [str(p) for p in paths],
        "accepted": len(accepted),
        "rejected": len(rejected),
        "reject_reasons_first_four_words": dict(reasons.most_common()),
        "selected_per_type": dict(Counter(q.type for q in questions)),
        "shortfall": shortfall,
    }
    (results / "validator-report.json").write_text(
        json.dumps({"summary": report, "rejected": rejected}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"questions -> {out}")
    return 0


def _closed_book_with_cache(ask, questions, cache_path: Path):
    """Closed-book answers, cached per question text and fetched in parallel.

    A failed call is not cached and counts as a refusal (it does not reject the question).
    """
    import json
    from concurrent.futures import ThreadPoolExecutor

    cache: dict[str, str] = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    missing = sorted({q for q in questions if q not in cache})

    def fetch(question: str):
        try:
            return question, ask(question)
        except Exception as exc:  # network or model error: leave uncached
            print(f"closed-book check failed: {type(exc).__name__}", file=sys.stderr)
            return question, None

    with ThreadPoolExecutor(max_workers=4) as pool:
        for question, reply in pool.map(fetch, missing):
            if reply is not None:
                cache[question] = reply
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"closed-book answers: {len(missing)} fetched, {len(cache)} cached")
    return lambda question: cache.get(question, "CANNOT")


def _run_rag_verify_sheet(args: argparse.Namespace) -> int:
    from langfuse_eval.rag_retrieval.curation import verification_sheet
    from langfuse_eval.rag_retrieval.questions import PACKAGE_ROOT, load_questions

    questions = load_questions(args.questions or _rag_questions_path())
    out = args.out or PACKAGE_ROOT / "rag_retrieval" / "verification_sheet.md"
    out.write_text(verification_sheet(questions), encoding="utf-8")
    print(f"verification sheet -> {out}")
    return 0


def _run_rag_verify_apply(args: argparse.Namespace) -> int:
    import json

    from langfuse_eval.rag_retrieval.curation import (
        apply_sheet,
        read_sheet,
        verified_share,
        write_questions,
    )
    from langfuse_eval.rag_retrieval.questions import load_questions

    path = args.questions or _rag_questions_path()
    questions = load_questions(path)
    try:
        verdicts = read_sheet(args.sheet.read_text(encoding="utf-8"))
    except ValueError as exc:
        print(f"verify-apply failed: {exc}", file=sys.stderr)
        return 1
    updated, unknown = apply_sheet(questions, verdicts)
    write_questions(path, updated)
    print(f"{len(verdicts)} verdicts read from {args.sheet}")
    if unknown:
        print(f"warning: ids not in {path.name}: {', '.join(unknown)}", file=sys.stderr)
    print(json.dumps(verified_share(updated), indent=2))
    return 0


def _corpus_pdf_dir() -> Path:
    from langfuse_eval.rag_retrieval.corpus import PDF_DIR

    return PDF_DIR


def _corpus_yaml_path() -> Path:
    from langfuse_eval.rag_retrieval.corpus import CORPUS_FILE

    return CORPUS_FILE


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
