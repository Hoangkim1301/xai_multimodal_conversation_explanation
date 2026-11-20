# 0005. Calibrate judges with annotation queues and Score Analytics

Status: accepted (2026-11-12)

## Context

The repo's judge-calibration process suggests a dedicated `judge-calibration/<name>` dataset with an exact-match evaluator.

## Decision

Judges are calibrated on the smoke-suite run instead: the judge runs first, one annotation queue per judge holds every case, a human confirms or corrects each verdict, and agreement (Cohen's kappa, F1, confusion matrix, false-pass count) is read in Score Analytics. A judge is activated only if it reaches at least 85% agreement and has no false passes on the known failure items.

## Consequences

- Same measurements as the dedicated-dataset process, with fewer moving parts.
- Calibration covers only the smoke suite, so a rubric change after calibration (for example `no_unrequested_verdict` on 2026-11-19) needs its own check.
- Agreement numbers are in `langfuse_eval/judges/README.md`.
