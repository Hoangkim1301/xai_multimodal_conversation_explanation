"""Evaluation harness runner for the SIMXAI agent.

Drives the live LangGraph server (the same `xai_agent` graph the frontend
talks to, started via `langgraph dev` / scripts/start-system.ps1) through the
conversations defined in test_cases.json, and records what the agent actually
did (tool selected, arguments extracted, final response) so metrics.py can
score it against ground truth.

There is deliberately no direct import of backend/src/agent — the whole point
of driving it through the LangGraph SDK is to evaluate the same code path the
real frontend exercises (system prompt, routing, validation, clarification),
not a shortcut around it. The FastAPI backend (port 8001 by default) is used
only for its /health and /models endpoints, to resolve model_id placeholders
and confirm the stack is up before spending time on slow LLM calls.

Usage:
    python -m evaluation.runner --model-map diabetes=<model_id> spam=<model_id>
    python -m evaluation.runner --cases tabular_prediction_single_turn
    python -m evaluation.runner --judge   # also run faithfulness/contextualization
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx
from langgraph_sdk import get_sync_client

from evaluation.eval_parsing import build_parsing_accuracy_report
from evaluation.generate_multimodal_dataset import DEFAULT_OUTPUT_DIR, generate_dataset
from evaluation.metrics import (
    CaseResult,
    score_case,
    score_turn,
)

DEFAULT_LANGGRAPH_URL = "http://localhost:8123"
DEFAULT_API_URL = "http://localhost:8001"
ASSISTANT_ID = "xai_agent"
TEST_CASES_PATH = Path(__file__).resolve().parent / "test_cases.json"
DEFAULT_DATASET_ROWS = 1200
DEFAULT_DATASET_SEED = 42

# Model-sensitive tools that consume model_id placeholders in ground_truth_args
# (kept as a local constant rather than importing backend.src to keep this
# harness runnable without the backend package on sys.path).
MODEL_NAME_PLACEHOLDERS = {
    "Diabetes Risk Classifier": "diabetes",
    "SMS Spam Text Classifier": "spam",
}


@dataclass
class TurnTranscript:
    """Raw record of what happened on one turn, before scoring."""

    user_message: str
    ai_text: str
    tool_calls: list[dict[str, Any]]
    got_clarification: bool
    error: str | None = None


@dataclass
class RunReport:
    """Everything produced by one evaluation run, ready to serialize."""

    generated_at: float
    langgraph_url: str
    dataset: dict[str, Any] | None
    parsing: dict[str, Any]
    cases: list[dict[str, Any]]
    judge: dict[str, Any] | None = None
    errors: list[str] = field(default_factory=list)


def load_test_cases(path: Path = TEST_CASES_PATH) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["cases"]


def _substitute_model_name(text: str, model_map: dict[str, str] | None) -> str:
    """The test cases reference models by their display name (e.g. 'Diabetes
    Risk Classifier'); nothing to substitute here since the agent resolves
    model_id from the name via the catalog in its system prompt. model_map is
    kept for callers that want to sanity-check a model_id is registered."""
    return text


def check_stack_health(api_url: str = DEFAULT_API_URL, langgraph_url: str = DEFAULT_LANGGRAPH_URL) -> list[str]:
    """Return a list of problems; empty list means both services are reachable."""
    problems: list[str] = []
    try:
        resp = httpx.get(f"{api_url}/health", timeout=5.0)
        resp.raise_for_status()
    except Exception as exc:  # noqa: BLE001 - reporting reachability, not handling
        problems.append(f"FastAPI backend not reachable at {api_url}: {exc}")

    try:
        resp = httpx.get(f"{langgraph_url}/ok", timeout=5.0)
        resp.raise_for_status()
    except Exception as exc:  # noqa: BLE001
        problems.append(f"LangGraph server not reachable at {langgraph_url}: {exc}")

    return problems


def fetch_registered_models(api_url: str = DEFAULT_API_URL) -> list[dict[str, Any]]:
    resp = httpx.get(f"{api_url}/models", timeout=10.0)
    resp.raise_for_status()
    return resp.json().get("models", [])


def prepare_evaluation_dataset(
    *,
    rows: int = DEFAULT_DATASET_ROWS,
    seed: int = DEFAULT_DATASET_SEED,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    clean: bool = True,
) -> dict[str, Any]:
    """Generate the synthetic multimodal dataset used as evaluation data."""
    generate_dataset(rows=rows, output_dir=output_dir, seed=seed, clean=clean)
    metadata_path = output_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return {
        "name": metadata.get("name"),
        "n_samples": metadata.get("n_samples"),
        "seed": metadata.get("seed"),
        "output_dir": str(output_dir),
        "combined_csv": str(output_dir / metadata["files"]["combined"]),
        "tabular_csv": str(output_dir / metadata["files"]["tabular"]),
        "text_csv": str(output_dir / metadata["files"]["text"]),
        "image_csv": str(output_dir / metadata["files"]["image"]),
        "images_dir": str(output_dir / metadata["files"]["images_dir"]),
    }


class AgentDriver:
    """Thin wrapper around the LangGraph SDK sync client for one conversation."""

    def __init__(self, url: str = DEFAULT_LANGGRAPH_URL, timeout_seconds: float = 300.0):
        self.client = get_sync_client(url=url)
        self.timeout_seconds = timeout_seconds
        self.thread_id: str | None = None
        self._prior_message_count = 0

    def start_thread(self) -> str:
        thread = self.client.threads.create()
        self.thread_id = thread["thread_id"]
        self._prior_message_count = 0
        return self.thread_id

    def send_turn(self, user_message: str) -> TurnTranscript:
        """Send one human message, block until the graph finishes, and extract
        what the agent actually did on this turn from the resulting state."""
        assert self.thread_id is not None, "call start_thread() first"

        try:
            final_state = self.client.runs.wait(
                self.thread_id,
                ASSISTANT_ID,
                input={"messages": [{"role": "human", "content": user_message}]},
                raise_error=True,
            )
        except Exception as exc:  # noqa: BLE001 - surfaced in the transcript, not raised
            return TurnTranscript(
                user_message=user_message,
                ai_text="",
                tool_calls=[],
                got_clarification=False,
                error=str(exc),
            )

        # LangGraph's raise_error=True only covers server/HTTP-level failures.
        # An exception raised INSIDE a graph node (e.g. the LLM provider call
        # in call_model) does not propagate as a Python exception here at all
        # — runs.wait() returns normally with an {"__error__": {...}} payload
        # in place of the usual state dict. Without this check, a rate-limited
        # or otherwise failed LLM call is silently indistinguishable from the
        # agent legitimately choosing not to call a tool.
        if isinstance(final_state, dict) and "__error__" in final_state:
            node_error = final_state["__error__"]
            error_message = (
                f"{node_error.get('error', 'UnknownError')}: {node_error.get('message', '')}"
                if isinstance(node_error, dict)
                else str(node_error)
            )
            return TurnTranscript(
                user_message=user_message,
                ai_text="",
                tool_calls=[],
                got_clarification=False,
                error=error_message,
            )

        all_messages = final_state.get("messages", []) if isinstance(final_state, dict) else []
        # `messages` accumulates across the whole thread (MessagesState uses an
        # append reducer), so only look at what this turn actually added —
        # otherwise a no-tool-call turn could pick up a PRIOR turn's tool call.
        new_messages = all_messages[self._prior_message_count :]
        self._prior_message_count = len(all_messages)

        # A turn may loop agent -> tools -> agent, so the FIRST AIMessage with
        # tool_calls in this turn's new messages holds the actual tool
        # selection/arguments, while the LAST AIMessage (with no tool_calls)
        # holds the final natural-language response the user sees.
        ai_messages = [m for m in new_messages if m.get("type") == "ai" or m.get("role") == "assistant"]
        tool_messages = [m for m in new_messages if m.get("type") == "tool" or m.get("role") == "tool"]

        calling_ai = next((m for m in ai_messages if m.get("tool_calls")), None)
        tool_calls = list(calling_ai.get("tool_calls")) if calling_ai else []

        # Attach each tool call's raw result (from the matching ToolMessage,
        # matched by tool_call_id) so the faithfulness judge has ground truth
        # to compare the final response against.
        tool_messages_by_id = {m.get("tool_call_id"): m for m in tool_messages}
        for call in tool_calls:
            tool_msg = tool_messages_by_id.get(call.get("id"))
            if tool_msg is not None:
                call["result"] = _parse_tool_content(tool_msg.get("content"))

        final_ai = ai_messages[-1] if ai_messages else {}
        ai_text = _extract_text(final_ai.get("content"))

        # Clarification turns end the graph at the "clarify" node with a plain
        # text AIMessage and no tool_calls anywhere in this turn's new messages;
        # missing_args_info/routing_ok on the final state are the authoritative
        # signal (see backend/src/agent/nodes.py::clarify_missing_args).
        got_clarification = bool(
            not tool_calls
            and isinstance(final_state, dict)
            and (
                final_state.get("missing_args_info")
                or final_state.get("routing_ok") is False
            )
        )

        return TurnTranscript(
            user_message=user_message,
            ai_text=ai_text,
            tool_calls=tool_calls,
            got_clarification=got_clarification,
        )


def _parse_tool_content(content: Any) -> Any:
    """ToolMessage content is a JSON string per agent/tools/*/tool.py's dict
    returns; fall back to the raw string if it isn't valid JSON."""
    if isinstance(content, str):
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return content
    return content


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)
    return ""


def run_case(driver_factory, case: dict[str, Any]) -> tuple[CaseResult, list[TurnTranscript]]:
    """Run one full conversation (all its turns on one thread) and score it."""
    driver = driver_factory()
    driver.start_thread()

    turn_results = []
    transcripts: list[TurnTranscript] = []

    for idx, turn in enumerate(case["turns"]):
        transcript = driver.send_turn(turn["user"])
        transcripts.append(transcript)

        actual_tool = transcript.tool_calls[0]["name"] if transcript.tool_calls else None
        actual_args = transcript.tool_calls[0].get("args") if transcript.tool_calls else None

        turn_results.append(
            score_turn(
                turn_index=idx,
                user_message=turn["user"],
                expected_tool=turn.get("expected_tool"),
                ground_truth_args=turn.get("ground_truth_args"),
                actual_tool=actual_tool,
                actual_args=actual_args,
                expect_clarification=turn.get("expect_clarification", False),
                got_clarification=transcript.got_clarification,
            )
        )

    case_result = score_case(case_id=case["id"], level=case["level"], turn_results=turn_results)
    return case_result, transcripts


def run_evaluation(
    *,
    langgraph_url: str = DEFAULT_LANGGRAPH_URL,
    case_ids: list[str] | None = None,
    include_judge: bool = False,
    dataset_info: dict[str, Any] | None = None,
) -> RunReport:
    cases = load_test_cases()
    if case_ids:
        wanted = set(case_ids)
        cases = [c for c in cases if c["id"] in wanted]
        missing = wanted - {c["id"] for c in cases}
        if missing:
            raise ValueError(f"Unknown case id(s): {sorted(missing)}")

    def driver_factory() -> AgentDriver:
        return AgentDriver(url=langgraph_url)

    case_results: list[CaseResult] = []
    case_transcripts: dict[str, list[TurnTranscript]] = {}
    errors: list[str] = []

    for case in cases:
        print(f"[runner] running case '{case['id']}' ({len(case['turns'])} turn(s))...", file=sys.stderr)
        try:
            case_result, transcripts = run_case(driver_factory, case)
        except Exception as exc:  # noqa: BLE001 - one bad case shouldn't kill the run
            errors.append(f"case '{case['id']}' failed: {exc}")
            continue
        case_results.append(case_result)
        case_transcripts[case["id"]] = transcripts

        for t in transcripts:
            if t.error:
                errors.append(f"case '{case['id']}': turn error: {t.error}")

    parsing_report = build_parsing_accuracy_report(case_results)

    judge_summary: dict[str, Any] | None = None
    if include_judge:
        from evaluation.eval_llm_judge import run_judge_evaluation

        judge_summary = run_judge_evaluation(cases, case_transcripts)

    report = RunReport(
        generated_at=time.time(),
        langgraph_url=langgraph_url,
        dataset=dataset_info,
        parsing=parsing_report,
        cases=[_case_to_dict(cr, case_transcripts.get(cr.case_id, [])) for cr in case_results],
        judge=judge_summary,
        errors=errors,
    )
    return report


def _case_to_dict(case_result: CaseResult, transcripts: list[TurnTranscript]) -> dict[str, Any]:
    turns_out = []
    for turn_result, transcript in zip(case_result.turns, transcripts):
        d = asdict(turn_result)
        d["ai_text"] = transcript.ai_text
        d["error"] = transcript.error
        turns_out.append(d)
    return {
        "case_id": case_result.case_id,
        "level": case_result.level,
        "all_turns_correct": case_result.all_turns_correct,
        "turn_accuracy": round(case_result.turn_accuracy, 4),
        "turns": turns_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the SIMXAI evaluation suite against a live agent.")
    parser.add_argument("--langgraph-url", default=DEFAULT_LANGGRAPH_URL)
    parser.add_argument("--api-url", default=DEFAULT_API_URL)
    parser.add_argument("--cases", nargs="*", default=None, help="Specific case IDs to run (default: all)")
    parser.add_argument("--judge", action="store_true", help="Also run LLM-as-judge faithfulness/contextualization scoring")
    parser.add_argument("--out", default=None, help="Path to write the JSON report (default: stdout only)")
    parser.add_argument("--skip-health-check", action="store_true")
    parser.add_argument("--skip-dataset-generation", action="store_true", help="Do not generate the synthetic multimodal dataset before running cases")
    parser.add_argument("--dataset-rows", type=int, default=DEFAULT_DATASET_ROWS, help="Rows to generate before evaluation; must be >= 1000")
    parser.add_argument("--dataset-seed", type=int, default=DEFAULT_DATASET_SEED, help="Seed for reproducible synthetic data")
    parser.add_argument("--dataset-output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory for generated evaluation data")
    parser.add_argument("--no-clean-dataset", action="store_true", help="Keep existing files in the dataset output directory")
    args = parser.parse_args()

    dataset_info = None
    if not args.skip_dataset_generation:
        clean_dataset = not args.no_clean_dataset
        if clean_dataset and args.dataset_output_dir.exists():
            print(
                f"[runner] deleting existing dataset at {args.dataset_output_dir} before regeneration...",
                file=sys.stderr,
            )
        print(
            f"[runner] generating multimodal dataset ({args.dataset_rows} rows) at {args.dataset_output_dir}...",
            file=sys.stderr,
        )
        try:
            dataset_info = prepare_evaluation_dataset(
                rows=args.dataset_rows,
                seed=args.dataset_seed,
                output_dir=args.dataset_output_dir,
                clean=clean_dataset,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[runner] ERROR: dataset generation failed: {exc}", file=sys.stderr)
            sys.exit(1)
        print(f"[runner] dataset ready: {dataset_info['combined_csv']}", file=sys.stderr)

    if not args.skip_health_check:
        problems = check_stack_health(api_url=args.api_url, langgraph_url=args.langgraph_url)
        if problems:
            for p in problems:
                print(f"[runner] ERROR: {p}", file=sys.stderr)
            print(
                "[runner] Start the stack first (scripts/start-system.ps1) or pass --skip-health-check.",
                file=sys.stderr,
            )
            sys.exit(1)

    report = run_evaluation(
        langgraph_url=args.langgraph_url,
        case_ids=args.cases,
        include_judge=args.judge,
        dataset_info=dataset_info,
    )

    report_dict = asdict(report)
    output = json.dumps(report_dict, indent=2, default=str)

    if args.out:
        Path(args.out).write_text(output, encoding="utf-8")
        print(f"[runner] report written to {args.out}", file=sys.stderr)
    print(output)

    from evaluation.eval_parsing import format_report_text

    print("", file=sys.stderr)
    print(format_report_text(report.parsing), file=sys.stderr)

    if report.judge:
        print("", file=sys.stderr)
        print("=== Faithfulness / Contextualization (LLM-as-judge) ===", file=sys.stderr)
        print(f"  faithfulness_avg: {report.judge['faithfulness_avg']}", file=sys.stderr)
        print(f"  contextualization_avg: {report.judge['contextualization_avg']}", file=sys.stderr)

    if report.errors:
        print(f"[runner] {len(report.errors)} error(s) occurred:", file=sys.stderr)
        for e in report.errors:
            print(f"  - {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
