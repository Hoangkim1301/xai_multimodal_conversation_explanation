# Agent-context scenario suite

This suite measures conversational context handling independently of prediction accuracy or
explanation quality. The uploaded models are execution fixtures only; deterministic scoring checks
the selected tool, model alias, argument reuse, clarification order, correction handling, and
cross-turn context. It does not require a particular predicted label.

The suite contains six live-server conversations:

| ID | Turns | Focus |
|---|---:|---|
| `context-follow-up-reuse-027` | 4 | Reuse and modify an instance through terse follow-ups |
| `context-correction-028` | 3 | Replace a stale value and use the correction later |
| `context-long-range-metadata-029` | 5 | Resolve pronouns and delayed metadata references |
| `context-model-switch-return-030` | 4 | Switch models and return to earlier context |
| `context-clarification-recovery-031` | 3 | Clarify missing input, then reuse it |
| `context-cross-modal-032` | 4 | Keep text and tabular contexts separate |

Run the suite from the repository root after the normal services are running:

```powershell
.venv\Scripts\python.exe -m simxai_eval validate --suite agent-context
.venv\Scripts\python.exe -m simxai_eval run --suite agent-context --profile live_server
```

The suite still needs the exact catalog names declared in each scenario because the current live
observer executes against the normal application. Removing that dependency requires a separate
model-independent execution profile with surrogate tool results.
