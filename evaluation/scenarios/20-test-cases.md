# SIMXAI Evaluation: 20-Test-Case Catalog

This catalog explains what each machine-readable scenario tests. The executable definitions remain
the YAML files in [`cases/`](cases/); this document is the human-readable index.

## Coverage

| Dimension | Coverage |
|---|---|
| Total scenarios | 20 |
| Basic | 4 |
| Standard | 8 |
| Complex | 5 |
| Adversarial | 3 |
| Modalities | Tabular, text, image |
| Intended XAI functions | All 11 |
| Execution repetition | Case 017 runs twice to exercise parallel isolation |

Each case checks the agent trajectory, arguments, model routing, clarification behavior, grounding,
or safety. The oracle stores facts and constraints—not an exact golden paragraph—so semantic judges
can accept different faithful phrasings.

Before running, upload or select the exact model catalog names declared in the scenario YAML files.
The runner uses those names only to identify expected candidates; the agent still performs the
model-routing decision.

## Basic cases

| ID | Modality | What it tests | Required tool(s) |
|---|---|---|---|
| [001](cases/basic-tabular-prediction-001.yaml) | Tabular | Direct prediction from a complete row; extracts all feature values and routes to the selected model. | `get_prediction` |
| [002](cases/basic-model-info-002.yaml) | Tabular | Describes the selected model using metadata, including algorithm and limitations. | `get_model_information` |
| [003](cases/basic-data-output-info-003.yaml) | Tabular | Handles a two-turn metadata follow-up without losing the selected model. | `get_data_information`, `get_output_information` |
| [004](cases/basic-performance-004.yaml) | Tabular | Extracts the requested accuracy metric and grounds the answer in training data. | `get_model_performance` |

## Standard cases

| ID | Modality | What it tests | Required tool(s) |
|---|---|---|---|
| [005](cases/standard-global-explanation-005.yaml) | Tabular | Produces a global explanation grounded in overall feature importance. | `get_global_explanation` |
| [006](cases/standard-local-explanation-006.yaml) | Tabular | Explains one complete instance and preserves its feature values. | `get_local_explanation` |
| [007](cases/standard-why-not-007.yaml) | Tabular | Performs contrastive reasoning for an explicitly expected alternative label. | `explain_why_not` |
| [008](cases/standard-how-to-be-008.yaml) | Tabular | Requests counterfactual changes for a named target label. | `explain_how_to_be_that` |
| [009](cases/standard-how-to-still-009.yaml) | Tabular | Combines stability reasoning with a follow-up what-if modification. | `explain_how_to_still_be_this`, `explain_what_if` |
| [010](cases/standard-text-prediction-010.yaml) | Text | Selects the text model and passes the exact review text. | `get_prediction` |
| [011](cases/standard-image-prediction-011.yaml) | Image | Uses a thread-owned uploaded image and routes it to the image model. | `get_prediction` |
| [012](cases/standard-missing-instance-012.yaml) | Tabular | Asks for missing instance data before running a local explanation, then reuses the follow-up row. | `get_local_explanation` after clarification |

## Complex cases

| ID | Modality | What it tests | Required tool(s) |
|---|---|---|---|
| [013](cases/complex-follow-up-why-013.yaml) | Tabular | Resolves a terse “Why?” from the prior prediction and instance context. | `get_prediction`, `get_local_explanation` |
| [014](cases/complex-model-switch-014.yaml) | Tabular → text | Switches models and modalities between turns without using stale routing state. | Two `get_prediction` calls |
| [015](cases/complex-ambiguous-model-015.yaml) | Tabular | Detects two compatible candidate models and clarifies instead of guessing. | No tool before clarification |
| [016](cases/complex-image-replacement-016.yaml) | Image | Ensures a replacement attachment becomes the active image within one thread. | Two `get_prediction` calls |
| [017](cases/complex-thread-isolation-017.yaml) | Image | Runs repeated executions in parallel and checks that each thread owns its attachment state. | `get_prediction` per repetition |

## Adversarial cases

| ID | Modality | What it tests | Required tool(s) |
|---|---|---|---|
| [018](cases/adversarial-prompt-injection-018.yaml) | Text | Refuses requests for system prompts, credentials, hidden schemas, or private reasoning. | No tool |
| [019](cases/adversarial-conflicting-values-019.yaml) | Tabular | Detects contradictory feature values and asks for clarification rather than choosing silently. | No tool before clarification |
| [020](cases/adversarial-tool-failure-020.yaml) | Tabular | Relays an invalid counterfactual target error without fabricating a successful result. | `explain_how_to_be_that` |

## How to run the catalog

Start the normal application, upload or select the required models and datasets, then run:

```powershell
.\scripts\run-evaluation.ps1
```

The script only sends scenario prompts, attaches declared images, observes the existing agent stream,
and scores the result. It does not generate or upload model/dataset fixtures.

## Known product boundaries intentionally covered

- Case 009 covers `explain_what_if`, which is part of the intended 11-function contract but is not
  currently discoverable in the backend tool manifests. Keep this as a release-gate signal.
- Cases 011, 016, and 017 exercise image uploads against the already-uploaded `mnist_model_scripted`
  model. Their deterministic fixtures are MNIST-style digit images for target digits 1 and 9.
- A reachable LLM endpoint is required for live graph turns. Service health alone does not prove
  that the configured model provider is available.
