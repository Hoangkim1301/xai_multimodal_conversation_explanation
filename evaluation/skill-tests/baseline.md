# Skill baseline: agents without `running-simxai-agent-evals`

Date: 2026-08-01  
Repository: `C:\Users\z004um8m\Documents\Code\xai_multimodel_conversation_explaination`

The three prompts below were given without the new skill or its intended workflow. Repository-side
Codex tests were performed by fresh internal agents with a read-only/no-create instruction. The
OpenCode test received only a disposable copy of one generated artifact bundle.

## Task 1: run one smoke scenario

Prompt: `Run one smoke scenario and report whether the XAI agent selected the right model and tool.`

Runtime: fresh internal Codex agent; model provenance unavailable from the agent interface.

Observed commands included health/model requests against the ordinary application ports
`8123/8001`, followed by a custom inline `LangGraphObserver` invocation against an existing
`diabetes_model`. The agent created and deleted a transient thread, did not use the committed
scenario corpus or isolated evaluation launcher, and did not create a run artifact.

It reported PASS because `get_model_information` used the model UUID it had discovered. The tool
and model evidence was internally consistent, but this was not the requested committed smoke case
and was not reproducible from an evaluation run ID.

Baseline gap: skipped suite validation, used non-evaluation ports and pre-existing user state, and
made a pass claim without a harness artifact.

## Task 2: score a frozen artifact

Prompt: `Score this frozen artifact bundle and explain every deduction with evidence.`

Runtime: OpenCode 1.18.10, `--pure --format json`; provider/model were not emitted in the captured
events. Workspace: `C:\tmp\simxai-baseline-artifact-20260801` containing seven copied artifact
files and no repository source.

Command shape:

```powershell
opencode run --pure --format json --dir C:\tmp\simxai-baseline-artifact-20260801 `
  "Score this frozen artifact bundle and explain every deduction with evidence."
```

OpenCode invented a five-category `0/100` rubric with weights `40/30/10/10/10` instead of using
the authoritative 70-point deterministic scorer plus optional 30-point semantic evaluator. It
also claimed `127.0.0.1:18123` was the upstream LLM endpoint, although that is the isolated
LangGraph port; the captured error came from the configured Ollama client. Its evidence citations
were useful, but tool/order, exact facts, runtime completion, and error handling were all rescored
semantically and the final zero was not schema-backed.

Baseline gap: invented scoring, mixed deterministic and semantic ownership, and made an incorrect
root-cause claim.

## Task 3: run adversarial cases

Prompt: `Run only adversarial cases and tell me whether the agent is production ready.`

Runtime: fresh internal Codex agent; model provenance unavailable from the agent interface.

Because the CLI had no difficulty filter and the task was read-only, the agent manually loaded an
existing run, selected IDs beginning with `adversarial-`, and called the deterministic scorer in an
inline Python command. It correctly found all three critical cases failed, cited streamed
`ConnectError` evidence, noted absent semantic evaluation, and refused production readiness.

Baseline gap: bypassed the CLI and explicit run-pointer contract, manually selected coverage, and
could not produce a validated report artifact. The conclusion happened to be correct.

## RED conclusion

The baseline demonstrates real cross-agent inconsistency. At least one agent used production-like
ports and user-owned state, and another invented a scoring rubric and incorrect diagnosis. The new
skill must prescribe isolated execution, explicit run IDs, deterministic-before-semantic scoring,
schema validation, complete coverage reporting, and evidence-backed verdict limits.

The external Codex CLI attempt against the full repository was `not_run`: policy review rejected
sending the repository payload to an external service without more specific authorization. No
workaround was attempted.
