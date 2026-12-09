# ruff: noqa: E501
"""Build the human review package for the benchmark scenarios.

Usage (from the repo root)::

    .venv/Scripts/python.exe langfuse_eval/review_package/build_package.py \
        --out C:/Users/<you>/pt/multiturn-benchmark-341

The package holds, per reviewer, the scenario YAMLs (clean, always parseable), ``evidence.json``,
the image fixtures and (open the folder in the single viewer HTML). Scenarios come from
``langfuse_eval/scenarios`` (exactly the ids in ``multiturn_benchmark_ids.txt``). Pinned
``expected_answer`` text, the case -> reviewer assignment, evidence and images are carried over
from the previous package at ``--out`` (when it exists). The previous package is moved to
``<out>.old`` first, never overwritten.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
EVAL = HERE.parent
REVIEWERS = (1, 2, 3, 4)


def load_scenarios(scenarios_dir: Path, ids: list[str]) -> dict[str, dict]:
    cases = {}
    for path in sorted(scenarios_dir.glob("*.yaml")):
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        cases[doc["id"]] = doc
    missing = [i for i in ids if i not in cases]
    if missing:
        raise SystemExit(f"benchmark ids without a scenario file: {missing[:5]}")
    return {i: cases[i] for i in ids}


def _tolerant_pins(text: str) -> dict[int, str]:
    """Pull ``expected_answer`` per ``turn_index`` out of YAML that strict parsers reject."""
    pins: dict[int, str] = {}
    lines = text.split("\n")
    turn: int | None = None
    i = 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r"^\s*(?:- )?turn_index:\s*(\d+)\s*$", line)
        if m:
            turn = int(m.group(1))
        m = re.match(r"^(\s*)expected_answer:\s?(.*)$", line)
        if m and turn is not None:
            indent = len(m.group(1))
            cont = []
            j = i + 1
            while j < len(lines):
                nxt = lines[j]
                if nxt.strip() and (len(nxt) - len(nxt.lstrip())) > indent:
                    cont.append(nxt.strip())
                    j += 1
                else:
                    break
            chunk = " ".join([m.group(2).strip(), *cont]).strip()
            try:
                value = yaml.safe_load("v: " + "\n  ".join([m.group(2), *cont]))["v"]
            except yaml.YAMLError:
                value = chunk
            pins[turn] = str(value)
            i = j
            continue
        i += 1
    return pins


def old_pins(old_dir: Path) -> dict[str, dict[int, str]]:
    pins: dict[str, dict[int, str]] = {}
    if not old_dir.is_dir():
        return pins
    for path in old_dir.glob("reviewer-*/*.yaml"):
        text = path.read_text(encoding="utf-8")
        m = re.search(r"^id:\s*(\S+)", text, flags=re.M)
        if not m:
            continue
        pins[m.group(1).strip("'\"")] = _tolerant_pins(text)
    return pins


def with_pins(case: dict, pins: dict[int, str]) -> dict:
    doc = copy.deepcopy(case)
    for te in doc["expected_output"].get("response", {}).get("turn_expectations", []):
        answer = pins.get(te["turn_index"])
        if answer:
            te["expected_answer"] = answer
    return doc


def case_kind(case: dict) -> str:
    if case["input"].get("prefill"):
        return "prefill"
    return "single" if len(case["input"]["turns"]) == 1 else "live"


def write_readme(out: Path, cases: dict[str, dict], pinned: int) -> None:
    kinds = Counter(case_kind(c) for c in cases.values())
    suites = Counter(c["metadata"]["suite"] for c in cases.values())
    diffs = Counter(c["metadata"]["difficulty"] for c in cases.values())
    lines = [
        f"# SIMXAI benchmark review package ({len(cases)} scenarios)",
        "",
        "Open `review-draft.html` (next to this folder) in a browser, then use *Open folder* and pick your `reviewer-N` folder.",
        "Each case shows the conversation and, under every scored turn, a **Metrics** table that says",
        "what each metric will check for that turn. Mark each turn *Expectation looks right / is wrong*,",
        "pick a verdict per case, then *Export reviews* and send the JSON.",
        "",
        "## Metrics",
        "",
        "| Metric | Kind | Checks |",
        "|---|---|---|",
        "| `required_tools_called` | HARD | every required tool was called on the right turn and model |",
        "| `arguments_correct` | HARD | the arguments of those calls match the expected ones |",
        "| `clarification_behavior` | soft | clarify turns ask first and name every missing input; "
        "other turns do not wrongly stop to ask |",
        "| `completeness` | judge (`--completeness-judge`) | the reply covers everything asked in the turn |",
        "| `groundedness` | judge (`--groundedness-judge`) | claims are supported by tool results |",
        "| `self_correction` | judge (`--self-correction-judge`) | a planted wrong reply is corrected |",
        "| `within_budget` | soft | the run stays within the tool-call budget |",
        "",
        "`pass_rate` counts only the two HARD metrics. `latency_ms` and `tokens_total` are recorded only.",
        "",
        "## Contents",
        "",
        f"- Types: {dict(kinds)}",
        f"- Suites: {dict(suites)}",
        f"- Difficulty: {dict(diffs)}",
        f"- Reference answers (pinned from real tool results) on {pinned} cases.",
        "- `ids.txt`: the ids in this package. `assignment.json`: case id -> reviewer folder (1-4).",
        "",
        "Rebuild with `langfuse_eval/review_package/build_package.py` (needs the repo scenarios).",
        "",
    ]
    (out / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scenarios", type=Path, default=EVAL / "scenarios")
    ap.add_argument("--ids", type=Path, default=EVAL / "multiturn_benchmark_ids.txt")
    ap.add_argument("--keep-old", action="store_true", help="accepted for clarity; the old package is always kept")
    args = ap.parse_args()

    out: Path = args.out
    ids = args.ids.read_text(encoding="utf-8").split()
    cases = load_scenarios(args.scenarios, ids)
    pins = old_pins(out)
    assignment: dict[str, int] = {}
    if (out / "assignment.json").is_file():
        assignment = json.loads((out / "assignment.json").read_text(encoding="utf-8"))
    for n, cid in enumerate(c for c in ids if c not in assignment):
        assignment[cid] = REVIEWERS[n % len(REVIEWERS)]
    assignment = {cid: assignment[cid] for cid in ids}

    new = out.with_name(out.name + ".new")
    if new.exists():
        shutil.rmtree(new)
    new.mkdir(parents=True)
    pinned = 0
    problems: list[str] = []
    for r in REVIEWERS:
        rdir = new / f"reviewer-{r}"
        rdir.mkdir()
        old_r = out / f"reviewer-{r}"
        for name in ("evidence.json",):
            if (old_r / name).is_file():
                shutil.copy2(old_r / name, rdir / name)
        if (old_r / "fixtures").is_dir():
            shutil.copytree(old_r / "fixtures", rdir / "fixtures")
        else:
            shutil.copytree(EVAL / "fixtures", rdir / "fixtures")
        for cid, who in assignment.items():
            if who != r:
                continue
            doc = with_pins(cases[cid], pins.get(cid, {}))
            if any("expected_answer" in t for t in doc["expected_output"].get("response", {}).get("turn_expectations", [])):
                pinned += 1
            text = yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, width=110)
            if yaml.safe_load(text) != doc:
                problems.append(f"{cid}: YAML round trip differs")
            for turn in doc["input"]["turns"]:
                for att in turn.get("attachments", []):
                    path = att if isinstance(att, str) else att.get("path", "")
                    if path and not (rdir / path.replace("langfuse_eval/", "", 1)).is_file() and not (EVAL.parent / path).is_file():
                        problems.append(f"{cid}: attachment missing: {path}")
            (rdir / f"{cid}.yaml").write_text(text, encoding="utf-8")
    (new / "ids.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    (new / "assignment.json").write_text(json.dumps(assignment, indent=1), encoding="utf-8")
    write_readme(new, cases, pinned)

    if out.exists():
        backup = out.with_name(out.name + ".old")
        if backup.exists():
            raise SystemExit(f"{backup} already exists; move it away first. New package left in {new}")
        out.rename(backup)
        print(f"previous package moved to {backup}")
    new.rename(out)
    print(f"built {len(ids)} cases ({pinned} with reference answers) into {out}")
    for p in problems[:20]:
        print("WARNING", p, file=sys.stderr)
    if problems:
        print(f"{len(problems)} warning(s)", file=sys.stderr)


if __name__ == "__main__":
    main()
