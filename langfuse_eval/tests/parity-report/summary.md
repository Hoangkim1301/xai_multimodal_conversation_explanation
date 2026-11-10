# Parity comparison: new code scores vs. the Plan 2 goldens

Derived view of `comparison.json`; canonical artifacts are the golden files
plus this report. Never put this summary into `run-index.json`.

- goldens compared: 39
- recorded runs compared: 270
- rows compared: 2640 (match 2640, mismatch 0)
- zeroing artifacts skipped: 60
- new-only rows (no old counterpart): 1080
- agreement rate over compared rows: 100.00%

## Mapping decisions applied during the review loop

1. `tool_selection_and_order` compares against the conjunction of
   `required_tools_called` and `forbidden_tools_avoided`: the old grader's
   component computed `matches is not None and not forbidden`, so the split
   scores must be combined to reproduce it bit for bit. The
   `forbidden_tool_execution` kind row stays a separate check.
2. The kind rows derive from `hard_failures_present`, which reproduces the
   old grader's precise conditions: `missing_required_arguments` only for
   paths missing on an aligned call, `wrong_modality_execution` only for
   routed-model mismatches on an aligned call,
   `execution_before_required_clarification` only with premature calls
   under `forbid_tools_before_clarification`.
3. Component rows for goldens carrying the `wrong_modality_execution`
   zeroing marker are recorded as `zeroing_artifact` (the old grader zeroed
   every component's points), while kind rows stay comparable because the
   old grader computed them before zeroing.

Review note (review finding 16): the old grader's `critical_crash` hard
failure maps to trace error events that conflate budget breaches and tool
crashes; the mapping row is correct as old semantics, so do not hunt
phantom crashes when a golden records a budget breach.

## Disagreements

(none)
