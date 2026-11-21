# Glossary

Terms used across SIMXAI. Keep entries short; decisions live in `docs/adr/`.

**SIMXAI**: the framework behind this project: one tool-calling LLM that bridges users to external XAI resources, replacing GUS-style pipelines.

**Core function**: one of the 10 data- and model-agnostic XAI functions (`get_prediction`, `get_local_explanation`, and so on). What-if requests use `get_prediction` on a modified instance; there is no separate what-if tool.

**Tool guard**: `XAIToolGuard` plus `conv/validator.py`, which refuse invalid tool calls so the model asks the user instead.

**Scenario**: one evaluation case, a YAML file with the user turns, the expected tool behavior and budgets. Scenario ids are unique across the whole Langfuse project.

**Suite**: a named set of scenarios, such as `smoke`. One Langfuse dataset per suite, `simxai/<suite>`.

**Smoke suite**: the 23-case suite used for judge calibration and baselines.

**Case run**: one execution of a scenario through the real SSE path, recorded as a transcript.

**Experiment**: one Langfuse run of a suite for one LLM, named `{llm}__{date}__r{i}`.

**Root observation**: the experiment item's top-level observation (`experiment-item-run`), whose output is the full transcript. Judges read it.

**Judge**: an LLM-as-a-judge evaluator that scores answer quality (groundedness, answer relevance, no causal overclaim, no unrequested verdict, no fabrication after failure).

**Verdict**: a judge's categorical result: `true`, `false` or `unknown`. `unknown` is never a pass.

**pass^k**: the share of items that pass in all k repeated runs of one model.

**Calibration**: measuring a judge's agreement with human labels before it goes live.

**Faithfulness**: responses are grounded in the XAI tool outputs, with no invented content.
