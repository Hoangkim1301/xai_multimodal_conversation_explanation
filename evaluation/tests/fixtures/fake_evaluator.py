import argparse
import json
from pathlib import Path


def valid_result(evaluator_id: str) -> dict:
    return {
        "evaluator_id": evaluator_id,
        "status": "completed",
        "faithful_synthesis_points": 14,
        "contextual_coherence_points": 9,
        "clarity_points": 4,
        "deductions": [],
        "error": None,
        "provenance": {"runtime": "fake"},
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    evaluator_id = f"fake-{args.mode}"
    output = Path(args.output)

    if args.mode == "invalid-json":
        output.write_text("not json", encoding="utf-8")
        return 0
    if args.mode == "write-extra-file":
        Path("unexpected.txt").write_text("mutation", encoding="utf-8")
        output.write_text(json.dumps(valid_result(evaluator_id)), encoding="utf-8")
        return 0
    if args.mode == "json-events":
        print(json.dumps({"type": "step_start", "part": {"text": "ignored"}}))
        print(
            json.dumps(
                {
                    "type": "text",
                    "part": {"text": json.dumps(valid_result(evaluator_id))},
                }
            )
        )
        return 0
    if args.mode == "inspect-inputs":
        result = valid_result(evaluator_id)
        result["provenance"] = {
            "workspace_files": sorted(path.name for path in Path.cwd().iterdir())
        }
        output.write_text(json.dumps(result), encoding="utf-8")
        return 0
    output.write_text(json.dumps(valid_result(evaluator_id)), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
