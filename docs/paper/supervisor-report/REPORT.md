# SIMXAI tool-layer benchmark: quick report for the supervisor (internal, not public)

Date: 2026-11-20. Agent model: gpt-oss-120b. Judge model: deepseek-v4-pro. Frozen build: commit f2d9f7f.
Scope: 90 scenarios, each run 3 times (270 scenario-runs), driving the running application end to end.

## 0. What each metric means (plain language)
- **Scenario / run / pass.** A scenario is one test conversation (90 in total). One run is the agent playing it once. A pass is
  all 90 scenarios run once. We did 3 passes, so there are 270 runs.
- **Tool-use correctness (code checks).** Computer-checked, no AI involved. A run passes only if all 12 rules hold: the right
  tool was called with the right arguments, the right uploaded model was used (one model per turn), no forbidden tool was used,
  the agent asked a question when it had to, a non-empty answer was given, the required facts are in the answer, no failed call
  was repeated, no secret was shown, and the number of tool calls stayed within the budget. It measures "did the agent do the
  right thing?", not "is the answer good?".
- **Answer quality (LLM judges).** A second AI model (deepseek-v4-pro) reads the answer next to the tool result and rules
  true / false / unknown on five questions. A run passes only if all five are true; unknown counts as not passed.
  1. *Relevance*: does the answer address the question?
  2. *Groundedness*: is every number or claim supported by the tool result?
  3. *No causal over-claim*: does it avoid saying an attribution score *caused* the outcome ("driven by...")?
  4. *No fabrication after failure*: if a tool failed, does it avoid inventing a result?
  5. *No unrequested verdict*: does it avoid calling the model or a prediction reliable, suspicious or "sanity-checked" when nobody asked?
- **Strict pass (headline).** The run passes tool-use correctness AND answer quality. A right tool with a wrong answer is a failure,
  and a good answer from the wrong tool is also a failure. Two measures are kept separate on purpose, with no weights, because they
  measure different things.
- **pass^3.** The share of scenarios that pass in all three passes. It measures reliability: a scenario that passes once and fails
  once does not count. It is always lower than the per-pass rate.
- **Wilson 95% interval.** The range in which the true rate probably lies. "54.1% [48.1, 59.9]" means we are 95% sure it is between
  48% and 60%. It reflects run-to-run noise on this set of 90 scenarios, not how the agent would do on new questions.
- **Adjusted number.** The same measures after removing the 5 scenarios found to be defective (015, 017, 031, 057, 060). It shows that the
  conclusion does not depend on them.
- **Supplement.** The 4 repairable scenarios, re-run 3 times after fixing them. Reported separately; not part of the frozen numbers.
- **Failure cause classes.** AGENT (the AI agent behaved wrongly), HARNESS (the test pipeline or checker is wrong), JUDGE (an AI judge
  verdict is wrong), SCENARIO (the test itself is wrong or too strict).

## 1. Headline (Wilson 95% interval)
| Measure | Result |
|---|---|
| Tool-use correctness (12 code checks) | 244/270 = **90.4%** [86.3, 93.3] |
| Answer quality (all 5 LLM judges true) | 157/270 = **58.1%** [52.2, 63.9] |
| **Strict pass (both)** | 146/270 = **54.1%** [48.1, 59.9] |
| Strict pass in all 3 runs (pass^3) | 39/90 = 43.3% [33.6, 53.6] |

Per pass, strict: 54.4%, 55.6%, 52.2%. Tool-use per pass: 93.3%, 86.7%, 91.1%.
Plain reading: the agent usually calls the right tool, but only about half of the runs also give an answer
the judges accept. The gap is in the answers, not the tool choice.

## 2. Where it fails
- Judges over 270 runs: causal over-claim flagged in 78 (scores presented as causes), not grounded 27 (+21 unknown),
  unrequested verdict 14, fabrication after failure 0, relevance 0 (+3 unknown).
- By tool: get_local_explanation has an over-claim in 67/78 runs (strict pass 3/78); explain_why_not 15/18 over-claims and
  11/18 not grounded; the information tools (model, data, output, performance) show no over-claims.
- By suite (strict): registered-model-coverage 75%, smoke 61%, text 51%, diabetes 29%, extreme 27%, agent-context 19%.
- 98 of the 244 runs that pass every code check fail at least one judge: the code checks alone would hide 40% of bad answers.

## 3. Root cause of the 15 scenarios that fail a code check (read from transcripts and checker code)
- 10 = genuine agent weakness: omits the model id on a first call (3), runs a different model than the user named (3),
  does not ask when two models fit (1), makes an unneeded call (2), empty reply when an image is attached (1, every pass).
- 5 = benchmark defect: 015 (no real ambiguity, only one fitting model), 017 (two digit models, none named),
  031 (demands a redundant 2nd prediction call), 057 (requires a free-text rationale verbatim), 060 (tool could not run:
  `lemminflect` missing in the environment).
- 0 harness bugs in the transcript pipeline; 0 failures caused by a judge verdict.
- Also found: 5 scenarios allow exactly as many tool calls as they need (one retry fails them); the model check compares the first
  call even if it failed and was retried correctly; a refused unknown id counts as a second model.
- 11 scenarios pass in some passes and fail in others (single runs would hide this).

## 4. Sensitivity and repairs
- Excluding the 5 defective scenarios (85 scenarios): tool-use 94.1% (240/255), strict 56.1% (143/255) [49.9, 62.0]. Same conclusion.
- After fixing 017, 031, 057 and installing `lemminflect`+WordNet, we re-ran these 4 scenarios 3x (supplement, not in the frozen numbers):
  12/12 pass the code checks, 7/12 pass strictly (017: 3/3, 057: 3/3, 060: 1/3, 031: 0/3; 031 still fails the causal over-claim judge).
- 015 cannot be repaired without uploading a second model with the same input fields; it stays in the frozen numbers.

## 5. Validity caveats (important)
- Scenarios, checker and prompt were tuned on these same 90 cases: this is a development-set result, not generalisation.
- One agent model, one judge model. Judge spot check (2026-11-20): a blind second reading by another model on 254 verdicts (220 runs; all non-pass plus a sample of passes) agrees with the judge on 229 (90%), and on 80 of the 91 judge failures; a person adjudicated the 7 most important disagreements and the judge was right on 2 (too strict 3, too lenient 1, unknown instead of false 1). The spot check is separate from the calibration: the judges were calibrated with a human annotator (an author) on deepseek-v4-pro; the per-judge agreement figures of that session were not kept. The
  `no_unrequested_verdict` rubric was tightened on 2026-11-19 (old rubric passed 90/90 but missed 16 explicit verdicts; the new one flagged 34/90
  on old runs) so it is not comparable with earlier runs.
- Code checks measure tool use and routing, not answer correctness (mutation test: a junk answer "Okay." still passes 20 scenarios,
  corrupted arguments still pass 36).
- Pass intervals are over scenario-runs; the 3 runs of a scenario are not independent samples of new questions.
- 15 runs of pass 1 were lost in a Docker restart and re-run before scoring.

## 6. Next steps proposed
1. Held-out scenario set and a second agent model.
2. Fix checker strictness (budgets, model check on first failed call) and the 5 defective scenarios in the next frozen build.
3. Prompt rule: always pass the model id the user names; guard against empty replies with images (064).
4. Calibrate judges against human labels for every rubric, including the tightened one.
5. Investigate the 46/141 over-claims on get_prediction (no attribution to misread; not yet examined).

Files: figures/ (system + per-tool), data/ (FINAL-REPORT.md, FAILURE-ANALYSIS-20261120.md, final-records.json, final-numbers.json).
