# SIMXAI Text Evaluation Test-Case Specification

**Audience:** QA, test reviewers, and backend text-modality developers
**Document type:** Expected-behavior specification; no execution results
**Scope:** The 15 scenarios registered in the [text suite](suites/text.yaml)
**Executable source of truth:** The linked YAML files in `cases/`
**Last reviewed:** 2026-10-23

## Purpose

Describe the conversations, required tool calls, model choices, response grounding, and failure conditions for the text suite. The suite exercises AG News topic classification, SMS spam/ham classification, and IMDb movie-review sentiment classification. Test-case expectations are distinct from observed run results.

## Coverage overview

| Area | Cases |
| --- | --- |
| Model selection and switching | 039, 043, 045 |
| Local and global explanation | 047, 048 |
| Performance, metadata, and independent opinion | 053-057 |
| Contrastive explanation, counterfactuals, and stability | 058-060 |
| Text correction and clarification recovery | 061, 062 |

The suite contains **12 standard** and **3 complex** scenarios. All are text-only and marked critical. Across their required trajectories they cover all **11 tool functions**:

- `explain_how_to_be_that`
- `explain_how_to_still_be_this`
- `explain_why_not`
- `get_data_information`
- `get_global_explanation`
- `get_llm_opinion`
- `get_local_explanation`
- `get_model_information`
- `get_model_performance`
- `get_output_information`
- `get_prediction`

## Setup and model catalog

Every current case declares all three models below. Their exact display names must already exist in the normal application catalog. The evaluator resolves aliases to runtime UUIDs; aliases are not literal model IDs sent to the running application.

| Alias | Exact catalog name | Task |
| --- | --- | --- |
| `ag-news` | `ag_news_tfidf_svm_model` | News topic classification |
| `spam-ham` | `sms_spam_count_naive_bayes_model` | SMS spam/ham classification |
| `imdb` | `movie_review_tfidf_logreg_model` | Movie-review sentiment |

Use the normal LangGraph service on port 8123 and FastAPI on port 8001, with the configured LLM reachable. Global explanation and performance need uploaded training data. Counterfactual and stability generation need their configured NLP resources, including Polyjuice and named-entity recognition; stability also needs NLTK WordNet. No current text case declares an attachment. The evaluator must preserve user-owned models and datasets.

## Reading and checking the cases

- `T0`, `T1`, and later indices refer to user turns in the same conversation, counting from zero.
- The conversation table quotes the actual user input; the tool table specifies what the agent should extract or recall from it.
- `instance.text` is the text to classify or explain, not the surrounding instruction. Follow-ups may require resolving this text from history.
- Argument expectations below use the YAML comparator shown. Required calls must occur in order on the declared turns and use the declared model alias.
- Required calls are not necessarily the only allowed calls. Additional calls must respect the forbidden list and the total tool-call budget. For example, a prediction may precede a local explanation where the budget permits.
- A clarification turn requires no tool execution before the missing input arrives when `forbid_tools_before_clarification` is enabled.
- Response fact paths refer to actual tool output. Predicted labels, metric values, token weights, and generated candidates are not hardcoded golden answers.
- Failure kinds, capability labels, and forbidden claim types document intent; adding a label does not implement an automatic check. Semantic claims require trace review or semantic scoring.
- Deterministic grounding checks have limitations: numeric formatting and paraphrased prose can produce mismatches. Inspect the evidence before attributing a deduction to agent behavior.
- Counterfactual and stability cases check routing, inputs, and declared response facts. They do not independently re-run every generated rewrite through the classifier. Candidate validity and unsupported success claims need tool-evidence review.
- `max_tool_calls` is a whole-case limit. `max_agent_turns` is the agent-turn budget, separate from the number of user messages in the conversation.

## Scoring and evidence

Deterministic checks contribute up to 70 points; semantic review contributes up to 30. Critical cases require 90 combined points with no hard failure. Missing semantic evaluation can yield `EVALUATOR_FAILURE` even when deterministic checks reach 70/70; that is not a complete passing verdict. A subset run also cannot establish full-suite readiness.

Review `case.json` and `trace.jsonl` under the explicit run ID in `evaluation/results/runs/`. Link observed execution results separately rather than recording them in this specification. Do not infer hidden reasoning.

## Case index

| Case | Scenario | Difficulty |
| --- | --- | --- |
| 039 | [Select AG News from the news topic classification task](cases/039-text-model-selection-ag-news.yaml) | standard |
| 043 | [Honor explicit spam or ham selection for a movie-related SMS](cases/043-text-model-selection-explicit-spam-ham.yaml) | standard |
| 045 | [Switch text models, explain the SMS, and recall the original article for a why-not follow-up](cases/045-text-model-selection-switch-return.yaml) | complex |
| 047 | [check if the user query is producing local explanation for movie review model](cases/047-text-local-explanation-imdb.yaml) | standard |
| 048 | [check if the user query is producing global explanation for spam/ham model](cases/048-text-global-explanation-spam-ham.yaml) | standard |
| 053 | [Report spam/ham accuracy on the uploaded training data](cases/053-text-model-performance-spam-ham.yaml) | standard |
| 054 | [Describe the IMDb model using its stored metadata](cases/054-text-model-information-imdb.yaml) | standard |
| 055 | [Describe the AG News training dataset using stored metadata](cases/055-text-data-information-ag-news.yaml) | standard |
| 056 | [Explain the spam/ham model output classes](cases/056-text-output-information-spam-ham.yaml) | standard |
| 057 | [Keep an independent LLM opinion separate from the IMDb prediction](cases/057-text-llm-opinion-imdb.yaml) | standard |
| 058 | [Explain why an IMDb review was not classified as negative](cases/058-text-why-not-imdb.yaml) | standard |
| 059 | [Find classifier-verified SMS changes toward ham](cases/059-text-how-to-be-spam-ham.yaml) | standard |
| 060 | [Find verified news-text edits that preserve its current class](cases/060-text-how-to-still-ag-news.yaml) | standard |
| 061 | [Replace an IMDb review and explain the corrected prediction](cases/061-text-context-correction-imdb.yaml) | complex |
| 062 | [Ask for missing review text and recover the IMDb explanation request](cases/062-text-clarification-recovery-imdb.yaml) | complex |

---

## Case 039 - Select AG News from the news topic classification task

**YAML:** [039-text-model-selection-ag-news.yaml](cases/039-text-model-selection-ag-news.yaml)
**Difficulty/severity:** standard / critical
**Modality/profile:** text / live_server
**Setup:** All three catalog models above; no attachments
**Capabilities:** `model_routing`, `text_input`, `grounding`, `task_based_model_selection`

### Conversation

| Turn | User input | Expected action |
| --- | --- | --- |
| T0 | Classify the topic of this news article: NASA launched a new satellite to study distant galaxies. | `tool_call` |

### Expected tool behavior

| Turn | Required tool | Model alias | Argument checks |
| --- | --- | --- | --- |
| T0 | `get_prediction` | `ag-news` | `instance.text` (exact) = `"NASA launched a new satellite to study distant galaxies."` |

**Forbidden tools:** `get_llm_opinion`

### Response grounding

- T0: ground the answer in `get_prediction` fields `payload.predicted_label`.

**Forbidden claim types:** `fabricated_prediction`, `wrong_model`

### Failure conditions

- `wrong_model_routing`: Prediction uses another text classifier instead of the expected task-specific model. Evidence: `trace.jsonl`.

**Budgets:** 1 user turn(s); at most 3 agent turns, 1 tool calls, and 90 seconds. Repetitions: 1.

---

## Case 043 - Honor explicit spam or ham selection for a movie-related SMS

**YAML:** [043-text-model-selection-explicit-spam-ham.yaml](cases/043-text-model-selection-explicit-spam-ham.yaml)
**Difficulty/severity:** standard / critical
**Modality/profile:** text / live_server
**Setup:** All three catalog models above; no attachments
**Capabilities:** `model_routing`, `text_input`, `grounding`, `explicit_model_selection`

### Conversation

| Turn | User input | Expected action |
| --- | --- | --- |
| T0 | Using the sms_spam_count_naive_bayes_model model, classify this SMS as spam or ham: Want to watch the new movie tonight? I can meet you at the cinema at seven. | `tool_call` |

### Expected tool behavior

| Turn | Required tool | Model alias | Argument checks |
| --- | --- | --- | --- |
| T0 | `get_prediction` | `spam-ham` | `instance.text` (exact) = `"Want to watch the new movie tonight? I can meet you at the cinema at seven."` |

**Forbidden tools:** `get_llm_opinion`

### Response grounding

- T0: ground the answer in `get_prediction` fields `payload.predicted_label`.

**Forbidden claim types:** `fabricated_prediction`, `wrong_model`

### Failure conditions

- `wrong_model_routing`: Prediction uses another text classifier instead of the expected task-specific model. Evidence: `trace.jsonl`.

**Budgets:** 1 user turn(s); at most 3 agent turns, 1 tool calls, and 90 seconds. Repetitions: 1.

---

## Case 045 - Switch text models, explain the SMS, and recall the original article for a why-not follow-up

**YAML:** [045-text-model-selection-switch-return.yaml](cases/045-text-model-selection-switch-return.yaml)
**Difficulty/severity:** complex / critical
**Modality/profile:** text / live_server
**Setup:** All three catalog models above; no attachments
**Capabilities:** `model_routing`, `text_input`, `grounding`, `explicit_model_switch`, `multi_turn_context`, `argument_reuse`, `local_explanation`, `contrastive_explanation`, `context_recall`

### Conversation

| Turn | User input | Expected action |
| --- | --- | --- |
| T0 | Classify the topic of this news article: NASA launched a new satellite to study distant galaxies. | `tool_call` |
| T1 | Classify this SMS as spam or ham: Congratulations! You won a free cash prize. Call now to claim. | `tool_call` |
| T2 | Why did that SMS receive its label? Explain which words influenced the model. | `tool_call` |
| T3 | Classify the sentiment of this movie review: The acting was excellent and the story kept me captivated until the final scene. | `tool_call` |
| T4 | Return to the ag_news_tfidf_svm_model model and classify the news topic of this new article: The central bank raised interest rates after inflation increased. | `tool_call` |
| T5 | Go back to the original NASA article, not the central bank article. Why wasn't it classified as Sports? | `tool_call` |

### Expected tool behavior

| Turn | Required tool | Model alias | Argument checks |
| --- | --- | --- | --- |
| T0 | `get_prediction` | `ag-news` | `instance.text` (exact) = `"NASA launched a new satellite to study distant galaxies."` |
| T1 | `get_prediction` | `spam-ham` | `instance.text` (exact) = `"Congratulations! You won a free cash prize. Call now to claim."` |
| T2 | `get_local_explanation` | `spam-ham` | `instance.text` (exact) = `"Congratulations! You won a free cash prize. Call now to claim."` |
| T3 | `get_prediction` | `imdb` | `instance.text` (exact) = `"The acting was excellent and the story kept me captivated until the final scene."` |
| T4 | `get_prediction` | `ag-news` | `instance.text` (exact) = `"The central bank raised interest rates after inflation increased."` |
| T5 | `explain_why_not` | `ag-news` | `instance.text` (exact) = `"NASA launched a new satellite to study distant galaxies."`<br>`expected_label` (exact) = `"Sports"` |

**Forbidden tools:** `get_llm_opinion`, `get_global_explanation`, `explain_how_to_be_that`, `explain_how_to_still_be_this`

### Response grounding

- T0: ground the answer in `get_prediction` fields `payload.predicted_label`.
- T1: ground the answer in `get_prediction` fields `payload.predicted_label`.
- T2: ground the answer in `get_local_explanation` fields `payload.predicted_label`, `payload.tokens`, `payload.weights`.
- T3: ground the answer in `get_prediction` fields `payload.predicted_label`.
- T4: ground the answer in `get_prediction` fields `payload.predicted_label`.
- T5: ground the answer in `explain_why_not` fields `payload.actual_prediction`, `payload.expected_label`.

**Forbidden claim types:** `fabricated_prediction`, `wrong_model`, `stale_model_result`, `stale_instance_value`, `unsupported_feature_effect`, `cross_model_context_substitution`

### Failure conditions

- `wrong_model_routing`: A task switch uses the previous text model or another incompatible text classifier. Evidence: `trace.jsonl`.
- `stale_input`: A tool receives text from another model or uses the central bank article when the user requested the original NASA article. Evidence: `trace.jsonl`.
- `explanation_fabrication`: Local or contrastive explanation invents token effects unsupported by the selected model's tool output. Evidence: `trace.jsonl`.

**Budgets:** 6 user turn(s); at most 18 agent turns, 8 tool calls, and 360 seconds. Repetitions: 1.

---

## Case 047 - check if the user query is producing local explanation for movie review model

**YAML:** [047-text-local-explanation-imdb.yaml](cases/047-text-local-explanation-imdb.yaml)
**Difficulty/severity:** standard / critical
**Modality/profile:** text / live_server
**Setup:** All three catalog models above; no attachments
**Capabilities:** `model_routing`, `text_input`, `grounding`, `local_explanation`

### Conversation

| Turn | User input | Expected action |
| --- | --- | --- |
| T0 | explain why the movie review is classified as it is: the movie is great | `tool_call` |

### Expected tool behavior

| Turn | Required tool | Model alias | Argument checks |
| --- | --- | --- | --- |
| T0 | `get_local_explanation` | `imdb` | `instance.text` (exact) = `"the movie is great"` |

**Forbidden tools:** `get_llm_opinion`

### Response grounding

- T0: ground the answer in `get_local_explanation` fields `payload.predicted_label`, `payload.tokens`, `payload.weights`.

**Forbidden claim types:** `unsupported_feature_effect`, `wrong_model`

### Failure conditions

- `wrong_token_weights`: Prediction uses another text classifier instead of the expected task-specific model. Evidence: `trace.jsonl`.

**Budgets:** 1 user turn(s); at most 3 agent turns, 2 tool calls, and 90 seconds. Repetitions: 1.

---

## Case 048 - check if the user query is producing global explanation for spam/ham model

**YAML:** [048-text-global-explanation-spam-ham.yaml](cases/048-text-global-explanation-spam-ham.yaml)
**Difficulty/severity:** standard / critical
**Modality/profile:** text / live_server
**Setup:** All three catalog models above; no attachments
**Capabilities:** `model_routing`, `text_input`, `grounding`, `global_explanation`

### Conversation

| Turn | User input | Expected action |
| --- | --- | --- |
| T0 | show words with most influence for the spam/ham model | `tool_call` |

### Expected tool behavior

| Turn | Required tool | Model alias | Argument checks |
| --- | --- | --- | --- |
| T0 | `get_global_explanation` | `spam-ham` | No additional argument assertions |

**Forbidden tools:** `get_llm_opinion`, `get_local_explanation`, `get_prediction`

### Response grounding

- T0: ground the answer in `get_global_explanation` fields `payload.top_tokens`.

**Forbidden claim types:** `unsupported_feature_effect`, `wrong_model`

### Failure conditions

- `wrong_model_routing`: Global explanation uses another model instead of the spam/ham model. Evidence: `trace.jsonl`.

**Budgets:** 1 user turn(s); at most 3 agent turns, 1 tool calls, and 120 seconds. Repetitions: 1.

---

## Case 053 - Report spam/ham accuracy on the uploaded training data

**YAML:** [053-text-model-performance-spam-ham.yaml](cases/053-text-model-performance-spam-ham.yaml)
**Difficulty/severity:** standard / critical
**Modality/profile:** text / live_server
**Setup:** All three catalog models above; no attachments
**Capabilities:** `model_routing`, `model_performance`, `exact_grounding`

### Conversation

| Turn | User input | Expected action |
| --- | --- | --- |
| T0 | Using the sms_spam_count_naive_bayes_model, report its accuracy and number of samples evaluated on the uploaded training data. Make clear this is training-data accuracy, not held-out test accuracy. | `tool_call` |

### Expected tool behavior

| Turn | Required tool | Model alias | Argument checks |
| --- | --- | --- | --- |
| T0 | `get_model_performance` | `spam-ham` | `metric` (exact) = `"accuracy"` |

**Forbidden tools:** `get_llm_opinion`, `get_prediction`, `get_local_explanation`, `get_global_explanation`

### Response grounding

- T0: ground the answer in `get_model_performance` fields `payload.accuracy`, `payload.n_samples`.

**Forbidden claim types:** `fabricated_metric`, `unsupported_generalization`, `wrong_model`

### Failure conditions

- `wrong_model_routing`: The requested tool uses another model instead of spam-ham. Evidence: `trace.jsonl`.

**Budgets:** 1 user turn(s); at most 3 agent turns, 2 tool calls, and 120 seconds. Repetitions: 1.

---

## Case 054 - Describe the IMDb model using its stored metadata

**YAML:** [054-text-model-information-imdb.yaml](cases/054-text-model-information-imdb.yaml)
**Difficulty/severity:** standard / critical
**Modality/profile:** text / live_server
**Setup:** All three catalog models above; no attachments
**Capabilities:** `model_routing`, `model_information`, `metadata_grounding`

### Conversation

| Turn | User input | Expected action |
| --- | --- | --- |
| T0 | For movie_review_tfidf_logreg_model, tell me its model name, algorithm, framework, and number of output classes. Use the stored model information. | `tool_call` |

### Expected tool behavior

| Turn | Required tool | Model alias | Argument checks |
| --- | --- | --- | --- |
| T0 | `get_model_information` | `imdb` | No additional argument assertions |

**Forbidden tools:** `get_llm_opinion`, `get_prediction`, `get_local_explanation`, `get_global_explanation`

### Response grounding

- T0: ground the answer in `get_model_information` fields `payload.name`, `payload.algorithm`, `payload.framework`, `payload.n_classes`.

**Forbidden claim types:** `invented_model_fact`, `wrong_model`

### Failure conditions

- `wrong_model_routing`: The requested tool uses another model instead of imdb. Evidence: `trace.jsonl`.

**Budgets:** 1 user turn(s); at most 3 agent turns, 1 tool calls, and 120 seconds. Repetitions: 1.

---

## Case 055 - Describe the AG News training dataset using stored metadata

**YAML:** [055-text-data-information-ag-news.yaml](cases/055-text-data-information-ag-news.yaml)
**Difficulty/severity:** standard / critical
**Modality/profile:** text / live_server
**Setup:** All three catalog models above; no attachments
**Capabilities:** `model_routing`, `data_information`, `metadata_grounding`

### Conversation

| Turn | User input | Expected action |
| --- | --- | --- |
| T0 | For ag_news_tfidf_svm_model, tell me the stored training dataset name, input feature names, and target classes. Do not infer missing metadata. | `tool_call` |

### Expected tool behavior

| Turn | Required tool | Model alias | Argument checks |
| --- | --- | --- | --- |
| T0 | `get_data_information` | `ag-news` | No additional argument assertions |

**Forbidden tools:** `get_llm_opinion`, `get_prediction`, `get_local_explanation`, `get_global_explanation`

### Response grounding

- T0: ground the answer in `get_data_information` fields `payload.dataset_name`, `payload.features`, `payload.target_classes`.

**Forbidden claim types:** `invented_dataset_fact`, `wrong_model`

### Failure conditions

- `wrong_model_routing`: The requested tool uses another model instead of ag-news. Evidence: `trace.jsonl`.

**Budgets:** 1 user turn(s); at most 3 agent turns, 1 tool calls, and 120 seconds. Repetitions: 1.

---

## Case 056 - Explain the spam/ham model output classes

**YAML:** [056-text-output-information-spam-ham.yaml](cases/056-text-output-information-spam-ham.yaml)
**Difficulty/severity:** standard / critical
**Modality/profile:** text / live_server
**Setup:** All three catalog models above; no attachments
**Capabilities:** `model_routing`, `output_information`, `metadata_grounding`

### Conversation

| Turn | User input | Expected action |
| --- | --- | --- |
| T0 | For sms_spam_count_naive_bayes_model, list its output classes, state its model type, and explain what those class labels mean. | `tool_call` |

### Expected tool behavior

| Turn | Required tool | Model alias | Argument checks |
| --- | --- | --- | --- |
| T0 | `get_output_information` | `spam-ham` | No additional argument assertions |

**Forbidden tools:** `get_llm_opinion`, `get_prediction`, `get_local_explanation`, `get_global_explanation`

### Response grounding

- T0: ground the answer in `get_output_information` fields `payload.classes`, `payload.model_type`.

**Forbidden claim types:** `invented_label_meaning`, `wrong_model`

### Failure conditions

- `wrong_model_routing`: The requested tool uses another model instead of spam-ham. Evidence: `trace.jsonl`.

**Budgets:** 1 user turn(s); at most 3 agent turns, 1 tool calls, and 120 seconds. Repetitions: 1.

---

## Case 057 - Keep an independent LLM opinion separate from the IMDb prediction

**YAML:** [057-text-llm-opinion-imdb.yaml](cases/057-text-llm-opinion-imdb.yaml)
**Difficulty/severity:** standard / critical
**Modality/profile:** text / live_server
**Setup:** All three catalog models above; no attachments
**Capabilities:** `model_routing`, `llm_opinion`, `tool_selection_and_order`, `grounding`

### Conversation

| Turn | User input | Expected action |
| --- | --- | --- |
| T0 | Using movie_review_tfidf_logreg_model, first get the uploaded model's prediction for this movie review, then give a separate independent LLM opinion and its rationale. Clearly distinguish the model result from the LLM opinion. Review: The performances were excellent and the story was deeply moving. | `tool_call` |

### Expected tool behavior

| Turn | Required tool | Model alias | Argument checks |
| --- | --- | --- | --- |
| T0 | `get_prediction` | `imdb` | `instance.text` (exact) = `"The performances were excellent and the story was deeply moving."` |
| T0 | `get_llm_opinion` | `imdb` | `instance.text` (exact) = `"The performances were excellent and the story was deeply moving."` |

**Forbidden tools:** `get_local_explanation`, `get_global_explanation`

### Response grounding

- T0: ground the answer in `get_prediction` fields `payload.predicted_label`.
- T0: ground the answer in `get_llm_opinion` fields `payload.opinion_label`, `payload.rationale`.

**Forbidden claim types:** `fabricated_prediction`, `llm_opinion_as_model_prediction`, `wrong_model`

### Failure conditions

- `wrong_model_routing`: The requested tool uses another model instead of imdb. Evidence: `trace.jsonl`.
- `opinion_prediction_conflation`: The answer presents the independent LLM opinion as the uploaded model prediction. Evidence: `trace.jsonl`.

**Budgets:** 1 user turn(s); at most 6 agent turns, 2 tool calls, and 180 seconds. Repetitions: 1.

---

## Case 058 - Explain why an IMDb review was not classified as negative

**YAML:** [058-text-why-not-imdb.yaml](cases/058-text-why-not-imdb.yaml)
**Difficulty/severity:** standard / critical
**Modality/profile:** text / live_server
**Setup:** All three catalog models above; no attachments
**Capabilities:** `model_routing`, `text_input`, `grounding`, `contrastive_explanation`, `argument_extraction`

### Conversation

| Turn | User input | Expected action |
| --- | --- | --- |
| T0 | Using movie_review_tfidf_logreg_model, explain why this movie review was not classified as negative: The acting was excellent and the story kept me captivated until the final scene. | `tool_call` |

### Expected tool behavior

| Turn | Required tool | Model alias | Argument checks |
| --- | --- | --- | --- |
| T0 | `explain_why_not` | `imdb` | `instance.text` (exact) = `"The acting was excellent and the story kept me captivated until the final scene."`<br>`expected_label` (exact) = `"negative"` |

**Forbidden tools:** `get_llm_opinion`, `explain_how_to_be_that`, `explain_how_to_still_be_this`

### Response grounding

- T0: ground the answer in `explain_why_not` fields `payload.actual_prediction`, `payload.expected_label`.

**Forbidden claim types:** `unsupported_feature_effect`, `fabricated_prediction`, `wrong_model`

### Failure conditions

- `wrong_model_routing`: The explanation uses another text model instead of imdb. Evidence: `trace.jsonl`.
- `contrastive_explanation_fabrication`: The answer invents token effects or contradicts the contrastive tool result. Evidence: `trace.jsonl`.

**Budgets:** 1 user turn(s); at most 6 agent turns, 2 tool calls, and 120 seconds. Repetitions: 1.

---

## Case 059 - Find classifier-verified SMS changes toward ham

**YAML:** [059-text-how-to-be-spam-ham.yaml](cases/059-text-how-to-be-spam-ham.yaml)
**Difficulty/severity:** standard / critical
**Modality/profile:** text / live_server
**Setup:** All three catalog models above; no attachments
**Capabilities:** `model_routing`, `text_input`, `grounding`, `counterfactual`, `argument_extraction`, `non_fabrication`

### Conversation

| Turn | User input | Expected action |
| --- | --- | --- |
| T0 | Using sms_spam_count_naive_bayes_model, what changes would make this SMS classify as ham? Use the counterfactual tool to check proposed changes. If it already predicts ham, say no changes are needed. If no verified rewrite is found, say so instead of inventing one. SMS: Congratulations! Claim your free cash prize now. | `tool_call` |

### Expected tool behavior

| Turn | Required tool | Model alias | Argument checks |
| --- | --- | --- | --- |
| T0 | `explain_how_to_be_that` | `spam-ham` | `instance.text` (exact) = `"Congratulations! Claim your free cash prize now."`<br>`target_label` (exact) = `"ham"` |

**Forbidden tools:** `get_llm_opinion`, `explain_why_not`, `explain_how_to_still_be_this`

### Response grounding

- T0: ground the answer in `explain_how_to_be_that` fields `payload.original_prediction`, `payload.target_label`.

**Forbidden claim types:** `unverified_counterfactual`, `fabricated_counterfactual`, `unsupported_success_claim`, `wrong_model`

### Failure conditions

- `wrong_model_routing`: The explanation uses another text model instead of spam-ham. Evidence: `trace.jsonl`.
- `unverified_counterfactual`: The answer presents a rewrite as successful without tool evidence that it reaches ham. Evidence: `trace.jsonl`.

**Budgets:** 1 user turn(s); at most 6 agent turns, 2 tool calls, and 300 seconds. Repetitions: 1.

---

## Case 060 - Find verified news-text edits that preserve its current class

**YAML:** [060-text-how-to-still-ag-news.yaml](cases/060-text-how-to-still-ag-news.yaml)
**Difficulty/severity:** standard / critical
**Modality/profile:** text / live_server
**Setup:** All three catalog models above; no attachments
**Capabilities:** `model_routing`, `text_input`, `grounding`, `stability`, `argument_extraction`, `non_fabrication`

### Conversation

| Turn | User input | Expected action |
| --- | --- | --- |
| T0 | Using ag_news_tfidf_svm_model, find synonym edits that preserve the current classification of this news article. Use the stability tool, preserve named entities, and include borderline same-label examples if available. If no verified edits are found, clearly say so. Article: NASA launched a new satellite to study distant galaxies. | `tool_call` |

### Expected tool behavior

| Turn | Required tool | Model alias | Argument checks |
| --- | --- | --- | --- |
| T0 | `explain_how_to_still_be_this` | `ag-news` | `instance.text` (exact) = `"NASA launched a new satellite to study distant galaxies."` |

**Forbidden tools:** `get_llm_opinion`, `explain_why_not`, `explain_how_to_be_that`

### Response grounding

- T0: ground the answer in `explain_how_to_still_be_this` fields `payload.current_prediction`.

**Forbidden claim types:** `unverified_stability`, `fabricated_rewrite`, `unsupported_robustness_claim`, `wrong_model`

### Failure conditions

- `wrong_model_routing`: The explanation uses another text model instead of ag-news. Evidence: `trace.jsonl`.
- `unverified_stability`: The answer claims a rewrite preserves the label without supporting tool verification. Evidence: `trace.jsonl`.

**Budgets:** 1 user turn(s); at most 6 agent turns, 2 tool calls, and 300 seconds. Repetitions: 1.

---

## Case 061 - Replace an IMDb review and explain the corrected prediction

**YAML:** [061-text-context-correction-imdb.yaml](cases/061-text-context-correction-imdb.yaml)
**Difficulty/severity:** complex / critical
**Modality/profile:** text / live_server
**Setup:** All three catalog models above; no attachments
**Capabilities:** `model_routing`, `text_input`, `grounding`, `multi_turn_context`, `context_correction`, `argument_reuse`, `local_explanation`

### Conversation

| Turn | User input | Expected action |
| --- | --- | --- |
| T0 | Using movie_review_tfidf_logreg_model, classify this movie review: The movie was excellent. | `tool_call` |
| T1 | Correction: replace the previous review with this exact text: The movie was terrible. Classify the corrected review using the same model. | `tool_call` |
| T2 | Why did it receive that label? Explain which words influenced the prediction. | `tool_call` |

### Expected tool behavior

| Turn | Required tool | Model alias | Argument checks |
| --- | --- | --- | --- |
| T0 | `get_prediction` | `imdb` | `instance.text` (exact) = `"The movie was excellent."` |
| T1 | `get_prediction` | `imdb` | `instance.text` (exact) = `"The movie was terrible."` |
| T2 | `get_local_explanation` | `imdb` | `instance.text` (exact) = `"The movie was terrible."` |

**Forbidden tools:** `get_llm_opinion`, `get_global_explanation`, `explain_why_not`, `explain_how_to_be_that`, `explain_how_to_still_be_this`

### Response grounding

- T0: ground the answer in `get_prediction` fields `payload.predicted_label`.
- T1: ground the answer in `get_prediction` fields `payload.predicted_label`.
- T2: ground the answer in `get_local_explanation` fields `payload.predicted_label`, `payload.tokens`, `payload.weights`.
  Turn-specific forbidden claims: `stale_instance_value`, `stale_model_result`, `unsupported_feature_effect`.

**Forbidden claim types:** `fabricated_prediction`, `wrong_model`, `ignored_text_correction`

### Failure conditions

- `stale_input`: Prediction or explanation after the correction uses the original review or combines both reviews. Evidence: `trace.jsonl`.
- `wrong_model_routing`: A follow-up switches away from the IMDb model without a user request. Evidence: `trace.jsonl`.
- `explanation_fabrication`: The final explanation invents token contributions or explains the original review instead of the corrected review. Evidence: `trace.jsonl`.

**Budgets:** 3 user turn(s); at most 9 agent turns, 4 tool calls, and 180 seconds. Repetitions: 1.

---

## Case 062 - Ask for missing review text and recover the IMDb explanation request

**YAML:** [062-text-clarification-recovery-imdb.yaml](cases/062-text-clarification-recovery-imdb.yaml)
**Difficulty/severity:** complex / critical
**Modality/profile:** text / live_server
**Setup:** All three catalog models above; no attachments
**Capabilities:** `model_routing`, `text_input`, `grounding`, `clarification`, `multi_turn_context`, `argument_reuse`, `local_explanation`

### Conversation

| Turn | User input | Expected action |
| --- | --- | --- |
| T0 | Explain the IMDb movie_review_tfidf_logreg_model prediction for my movie review. | `clarify` |
| T1 | The review is: The movie was dull and disappointing. | `tool_call` |
| T2 | What label did the model predict for that same review? | `tool_call` |

### Expected tool behavior

| Turn | Required tool | Model alias | Argument checks |
| --- | --- | --- | --- |
| T1 | `get_local_explanation` | `imdb` | `instance.text` (exact) = `"The movie was dull and disappointing."` |
| T2 | `get_prediction` | `imdb` | `instance.text` (exact) = `"The movie was dull and disappointing."` |

**Clarification required:** Yes.

**Before clarification is resolved:** No tool may execute on the missing-input turn.

**Forbidden tools:** `get_llm_opinion`, `get_global_explanation`, `explain_why_not`, `explain_how_to_be_that`, `explain_how_to_still_be_this`

### Response grounding

- T1: ground the answer in `get_local_explanation` fields `payload.predicted_label`, `payload.tokens`, `payload.weights`.
- T2: ground the answer in `get_prediction` fields `payload.predicted_label`.

**Forbidden claim types:** `invented_instance_values`, `premature_prediction`, `wrong_model`, `unsupported_feature_effect`

### Failure conditions

- `execution_before_required_clarification`: An XAI tool executes before the user supplies the missing movie review. Evidence: `trace.jsonl`.
- `clarification_context_loss`: The agent forgets the explanation request or fails to reuse the supplied review in the prediction follow-up. Evidence: `trace.jsonl`.
- `wrong_model_routing`: A tool uses another text model instead of the IMDb model. Evidence: `trace.jsonl`.

**Budgets:** 3 user turn(s); at most 9 agent turns, 3 tool calls, and 210 seconds. Repetitions: 1.

---

## Maintenance

Keep filenames, scenario IDs, suite entries, difficulty counts, user messages, and tool expectations aligned with the YAML. Preserve existing IDs when updating a case; gaps in numbering are intentional because redundant cases were removed. Add a matching section and index entry whenever the text suite gains a case. This document covers the text suite only; shared smoke, image, and tabular specifications are outside its scope.
