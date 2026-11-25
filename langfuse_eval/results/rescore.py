"""Re-score saved run snapshots with the current code scores. No agent, no Langfuse, no LLM.

Usage, from the repo root:

    .venv\\Scripts\\python.exe langfuse_eval/results/rescore.py \\
        langfuse_eval/results/baseline-2026-11-25/gpt-oss-120b.json \\
        langfuse_eval/results/baseline-2026-11-25/qwen-3.8-27b.json

Each snapshot is read from ``cases`` (scenario id -> exported run). The scenario is loaded from
``langfuse_eval/scenarios`` because a snapshot carries no metadata (no budgets). Judge verdicts are
not recomputed; they stay as stored in the snapshot.
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

from langfuse_eval.evaluators import evaluate_case
from langfuse_eval.report import default_hard_scores
from langfuse_eval.scenario import load_converted_scenario
from langfuse_eval.transcript import CaseTranscript

SCENARIOS = Path(__file__).resolve().parents[1] / "scenarios"


def rescore(path: Path, scenarios: Path = SCENARIOS) -> dict:
    cases = json.loads(path.read_text(encoding="utf-8"))["cases"]
    hard = default_hard_scores()
    failed: dict[str, list[str]] = {}
    totals: collections.Counter = collections.Counter()
    skipped: list[str] = []
    for scenario_id, exported in cases.items():
        try:
            case = load_converted_scenario(scenarios, scenario_id)
        except Exception:  # scenario was dropped after the baseline run
            skipped.append(scenario_id)
            continue
        transcript = CaseTranscript.model_validate(exported["output"]["transcript"])
        aliases = exported["output"].get("model_aliases") or {}
        scores = {s.name: s.value for s in evaluate_case(case, transcript, aliases)}
        bad = [name for name in hard if scores.get(name) is False]
        if bad:
            failed[scenario_id] = bad
        totals["calls"] += int(scores["tool_calls_total"])
        totals["refused"] += int(scores["refused_calls"])
        totals["over_budget"] += scores["within_budget"] is False
    return {"cases": len(cases) - len(skipped), "skipped": len(skipped), "failed": failed, **totals}


def main(args: list[str]) -> None:
    scenarios = SCENARIOS
    if args[:1] == ["--scenarios"]:
        scenarios, args = Path(args[1]), args[2:]
    for raw in args:
        result = rescore(Path(raw), scenarios)
        passed = result["cases"] - len(result["failed"])
        rate = 100 * passed / result["cases"]
        print(
            f"{Path(raw).name}: pass {passed}/{result['cases']} ({rate:.1f}%), "
            f"skipped {result['skipped']}"
        )
        print(
            f"  tool calls {result['calls']} (avg {result['calls'] / result['cases']:.2f}), "
            f"refused {result['refused']}, over budget (soft) {result['over_budget']}"
        )
        by_score = collections.Counter(n for names in result["failed"].values() for n in names)
        print(f"  failing hard scores: {dict(by_score.most_common())}")


if __name__ == "__main__":
    main(sys.argv[1:])
