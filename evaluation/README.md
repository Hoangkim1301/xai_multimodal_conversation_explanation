# SIMXAI agent evaluation

Human-readable scenario catalog: [evaluation/scenarios/20-test-cases.md](scenarios/20-test-cases.md).

This harness tests the conversational agent as a black box through the existing FastAPI and
LangGraph interfaces. It scores exact trajectory behavior deterministically and delegates only
semantic answer quality to an optional coding-agent evaluator.

## Quick start

From the repository root:

```powershell
python evaluation/scripts/build_fixtures.py
$env:PYTHONPATH = (Resolve-Path evaluation/src)
python -m simxai_eval.cli validate --suite smoke
.\scripts\start-evaluation-system.ps1 -RunId local-smoke
python -m simxai_eval.cli run --suite smoke --profile live_server --service-run-label local-smoke --langgraph-url http://127.0.0.1:18123 --api-url http://127.0.0.1:18001 --evaluator none
$evaluationRunId = (Get-Content evaluation/results/service-runs/local-smoke/run-id.txt -Raw).Trim()
python -m simxai_eval.cli score --run-id $evaluationRunId --evaluator none
python -m simxai_eval.cli report --run-id $evaluationRunId
.\scripts\stop-evaluation-system.ps1 -RunId local-smoke
```

Use `--evaluator codex` or `--evaluator opencode` for the optional 30-point semantic review.
Deterministic-only runs are useful diagnostics but intentionally do not produce a release verdict.

Generated fixtures, evaluator workspaces, run artifacts, uploads, logs, and PID records are ignored
by Git. Scenario YAML, schemas, fixture specifications, and this documentation are committed.

## Scoring

- Deterministic trajectory and grounding: 70 points.
- Semantic faithfulness, coherence, and clarity: 30 points.
- Normal cases require 80; critical cases require 90.
- Hard failures, missing semantic evaluation, incomplete suites, evaluator failures, and material
  judge disagreement prevent an automatic production verdict.

The runner sends only user turns and attachments to the XAI agent. Golden expectations remain in
the immutable artifact snapshot for later scoring and are never placed in the agent prompt.
