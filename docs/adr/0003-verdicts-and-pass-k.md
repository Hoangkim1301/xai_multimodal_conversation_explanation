# 0003. Categorical verdicts and per-model pass^k

Status: accepted (2026-11-11)

## Context

Langfuse returns our boolean judge scores as `NUMERIC` 1 and 0, judges can error on individual items, and the same question text can appear in more than one scenario.

## Decision

- Judge verdicts are categorical: `true`, `false` or `unknown`. `unknown` and a missing judge result are never a pass.
- Strings are normalized, and numeric 1 and 0 are accepted (`normalize_verdict`).
- Items are keyed by dataset item id, not by question text.
- pass^k is computed per model over its repeated runs, then models are compared (`compare_models`). Runs of different models are never pooled.
- The report warns when a judge prompt hash differs between compared runs.

## Consequences

- A failing judge shows up as `missing`, which lowers the reported pass rate instead of hiding.
- Run names must be unique per start so repeated runs do not collapse into one experiment.
