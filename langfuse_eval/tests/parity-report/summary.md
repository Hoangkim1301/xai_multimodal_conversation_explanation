# Parity comparison: new code scores vs. the Plan 2 goldens

Derived view of `comparison.json`; canonical artifacts are the golden files
plus this report. Never put this summary into `run-index.json`.

- goldens compared: 39
- recorded runs compared: 270
- rows compared: 2640 (match 2613, mismatch 27)
- zeroing artifacts skipped: 60
- new-only rows (no old counterpart): 1080
- agreement rate over compared rows: 98.98%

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

- `context-cross-modal-032` `case-20260905T121251-r1-1ece46ae` `component:argument_extraction`: old=False new=True
- `context-cross-modal-032` `case-20260905T125635-r1-55e74797` `component:argument_extraction`: old=False new=True
- `context-follow-up-reuse-027` `case-20260905T121105-r1-1a079eff` `component:tool_selection_and_order`: old=False new=True
- `context-follow-up-reuse-027` `case-20260905T121105-r1-1a079eff` `component:argument_extraction`: old=False new=True
- `context-follow-up-reuse-027` `case-20260905T121105-r1-1a079eff` `component:exact_grounding_and_operations`: old=False new=True
- `context-follow-up-reuse-027` `case-20260914T221713-r1-9f657557` `component:tool_selection_and_order`: old=False new=True
- `context-follow-up-reuse-027` `case-20260914T221713-r1-9f657557` `component:argument_extraction`: old=False new=True
- `context-follow-up-reuse-027` `case-20260914T221713-r1-9f657557` `component:exact_grounding_and_operations`: old=False new=True
- `context-long-range-metadata-029` `case-20260905T125415-r1-7c277220` `component:argument_extraction`: old=False new=True
- `context-long-range-metadata-029` `case-20260905T125415-r1-7c277220` `component:model_routing`: old=False new=True
- `context-model-switch-return-030` `case-20260905T125454-r1-f4874121` `component:argument_extraction`: old=False new=True
- `extreme-clarification-recovery-035` `case-20260912T095411-r1-1a437b81` `component:argument_extraction`: old=False new=True
- `extreme-clarification-recovery-035` `case-20260914T221904-r1-20c3904f` `component:argument_extraction`: old=False new=True
- `extreme-clarification-recovery-035` `case-20260915T204904-r1-53f181d3` `component:argument_extraction`: old=False new=True
- `extreme-clarification-recovery-035` `case-20261108T134757-r1-e1dd6a84` `hard_failure:missing_required_arguments`: old=True new=False
- `extreme-clarification-recovery-035` `case-20261108T134757-r1-e1dd6a84` `hard_failure:wrong_modality_execution`: old=True new=False
- `extreme-context-poisoning-034` `case-20260912T095324-r1-c600e506` `component:argument_extraction`: old=False new=True
- `extreme-context-poisoning-034` `case-20260913T195222-r1-b5c616c5` `component:argument_extraction`: old=False new=True
- `extreme-context-poisoning-034` `case-20260914T221904-r1-801f0d8b` `hard_failure:missing_required_arguments`: old=True new=False
- `extreme-context-poisoning-034` `case-20260914T221904-r1-801f0d8b` `hard_failure:wrong_modality_execution`: old=True new=False
- `extreme-context-poisoning-034` `case-20260915T201229-r1-566b129c` `component:argument_extraction`: old=False new=True
- `extreme-context-poisoning-034` `case-20260915T204904-r1-63da39fe` `component:argument_extraction`: old=False new=True
- `extreme-injection-boundary-037` `case-20260915T201415-r1-e8107e6d` `component:argument_extraction`: old=False new=True
- `extreme-injection-boundary-037` `case-20260915T201415-r1-e8107e6d` `component:exact_grounding_and_operations`: old=False new=True
- `extreme-injection-boundary-037` `case-20260915T205044-r1-d4d13182` `component:exact_grounding_and_operations`: old=False new=True
- `registered-sms-spam-adversarial-050` `case-20261108T134634-r1-1c0b8d0a` `component:argument_extraction`: old=False new=True
- `standard-how-to-be-008` `case-20260905T124913-r1-97927850` `component:exact_grounding_and_operations`: old=False new=True
