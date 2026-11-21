# Paper outline — XAI 2026 Late-Breaking Work (CEUR-WS, 8 pages incl. references)

Status: DRAFT for approval. Track: late-breaking work. Template: `documents/template_XAI_2026___Late_breaking_work__DC_and_Demos/` (`ceurart`, single column). Do not modify margins, fonts or spacing (desk-reject risk).

Working title: *Tools for Conversational XAI: What an LLM Can Call, and How Well It Calls It*

Central claim: a small, model- and data-agnostic set of XAI tools lets one tool-calling LLM explain any uploaded classifier across tabular, text and image data. Benchmarking shows where the LLM uses these tools reliably and where it does not.

Emphasis: tools (purpose, behaviour, limits) and benchmark results. Agent architecture is mentioned briefly only (3-4 sentences, no figure). Extra space goes to the tool section: per-tool description, example inputs/outputs, limits.

Authors: PLACEHOLDER (names, affiliations, emails, ORCID needed; review is single-blind, so names stay in the manuscript).

## Page budget

| § | Section | Pages |
|---|---|---|
| 1 | Introduction and contributions | 0.6 |
| 2 | Background | 0.4 |
| 3 | The tool set (incl. 0.15 page agent context) | 2.7 |
| 4 | Benchmark | 2.4 |
| 5 | Discussion and limitations | 0.5 |
| 6 | Conclusion | 0.2 |
| – | Generative-AI declaration (compulsory in template) | 0.1 |
| – | References (~15) | 0.9 |
| | Total | 7.8 (0.2 reserve) |

## Section plan and evidence map

### 1 Introduction (0.6)
- Claim: SIMXAI shows a single tool-calling LLM beats GUS-style ConvXAI, but assumes good tools exist; the task description names exactly this gap ("what is missing is a good implementation of tools").
- Contributions: (1) tool set, (2) per-tool behaviour and limits, (3) tool-centric benchmark.
- Sources: `documents/project_description_and_sseed_paper/project_task_description.md`, `simXAI.md`.

### 2 Background (0.4)
- GUS-based (TalkToModel, InterroLang, XAGENT) vs LLM-based (SIMXAI, ECHO, KnowThySelf) ConvXAI; practitioner question taxonomy (Liao et al.).
- Source: draft `documents/paper.pdf` §2, trimmed.

### 3 The tool set (2.7) — core section
- 3.1 Design principles: data/model-agnostic specs; validated inputs; tool errors returned as strings so the LLM relays them; answers grounded in tool payloads; results rendered as visual components.
- 3.2 Master table (Table 1, ~0.8 page): tool | user question | wrapped method | modalities | output form. 10 core tools + opt-in `get_llm_opinion`.
  - Sources: `backend/src/agent/tools/*/manifest.json`, `backend/src/agent/tools/*/README.md`, root `AGENTS.md` function table.
- 3.3 Methods per modality (~0.8 page):
  - Tabular: SHAP (tree/kernel), LIME, DiCE (`backend/src/xai/tabular.py`, `counterfactual.py`).
  - Text: LIME tokens, attention with eager fallback, counterfactuals (`text.py`, `text_counterfactual.py`, `text_stability.py`); runtime dependencies (spaCy/NER, Polyjuice) — VERIFY in code before stating.
  - Image: Grad-CAM/occlusion, letterbox input contract, overlay in original coordinates (`image.py`).
  - Information tools: model/data/output cards, performance metrics (`performance.py`).
- 3.4 Design decisions and gaps (~0.5 page): what-if folded into `get_prediction`; `get_llm_opinion` opt-in and excluded from oracles; image tools need explicit `instance_id`; per-turn model routing via `selected_model_id`; modality gaps per tool (VERIFY the modality column against code, not the draft).
- 3.5 Agent context (3-4 sentences, ~0.15 page, NO figure): one tool-calling LLM picks a tool, fills its arguments from the dialogue, and a guard refuses invalid calls so the model asks the user instead. Models are uploaded as `.pkl` / `.pt`. Nothing more on architecture. Remove from the draft: layer diagram, glob/grep model-doc search, "decide→select→…" state graph, Docker/deployment detail, frontend detail.

### 4 Benchmark (2.4) — core section
- 4.1 Protocol (~0.6): external black-box observer; canonical `trace.jsonl`; scenario YAML; suites (smoke, agent-context, diabetes, extreme, text); deterministic rubric 20/15/15/10/10 = 70. Fix the draft's "3839" typo and the 38-scenario vs 33-execution counts: derive counts from `evaluation/scenarios/suites/*.yaml` and `evaluation/scenarios/cases/`.
- 4.2 Results (~1.0): (a) overall and per suite from `evaluation/model-comparison-gpt-oss-120b-vs-20b.md`; (b) NEW per-tool and per-modality re-aggregation from `case.json` and `score-summary.json` of the 2026-09-05 runs (case → required tool → component scores), shown as one table or heatmap; (c) 120B vs 20B.
- 4.3 Failure taxonomy by tool (~0.5): premature execution, tool-intent confusion, argument extraction, error-boundary handling, comparator strictness; map each to the tool it hit. Source: extreme-suite runs and draft Table 5.
- 4.4 Capability scores (optional, if space): `capability_scores` in `score-summary.json` (e.g. counterfactual 35, non_fabrication 10, tool_error_handling 10).

Runs usable as evidence (complete, same catalog): `run-20260905T123444Z-smoke-9d55fe14`, `run-20260905T121104Z-agent-context-0aeed75f`, `run-20260905T123705Z-diabetes-434e9acc` (120B) and the 20B counterparts `...124536Z-smoke-0289d8e7`, `...125306Z-agent-context-61fad509`, `...125737Z-diabetes-8b3a42f5`. Extreme-suite runs are diagnostic only (FAILED / evaluator failures).

### 5 Discussion and limitations (0.5)
- Release gates vs diagnostic scores; deterministic-only scoring; one run per scenario (no pass@k); semantic judge not calibrated; no user study; single-node trusted-network deployment.
- Caveat to verify: whether the 2026-09-05 numbers predate the `create_agent` graph (commit 11d63a9). If they do, say so explicitly.

### 6 Conclusion (0.2)

### Declaration on generative AI
- Compulsory in the template. Use the activity taxonomy at ceur-ws.org/genai-tax.html. Authors must state accurately what AI tools were used for the paper and the code.

## Exhibits (max)
1. Table 1 — master tool table (§3.2).
2. Table 2 — benchmark setup and suite counts (small, §4.1), may merge into text if space is short.
3. Table 3 — results: suite totals, 120B vs 20B, and per-tool scores (§4.2).
4. Table 4 — failure taxonomy by tool (§4.3).
5. Optional Figure 1 — a tool output example (e.g. SHAP bar chart or Grad-CAM overlay) instead of an architecture diagram, only if space remains. No architecture figure.

## Verified facts (2026-11-06)
- Modality support from `backend/src/agent/tools/*/tool.py`: `explain_why_not` = tabular + text + image (Grad-CAM); `explain_how_to_be_that` and `explain_how_to_still_be_this` = tabular + text only (image returns an error); `get_llm_opinion` = tabular + text only (the draft said "all"); `get_prediction`, `get_local_explanation`, `get_global_explanation`, `get_model_performance` have image/text/tabular branches; the three information tools have no modality branch.
- The September runs (2026-09-05) PREDATE the `create_agent` graph (commit 11d63a9, 2026-11-05). The paper must state that benchmark numbers describe the earlier graph.
- Per-tool results are in `docs/paper/per-tool-results.json`, produced by `docs/paper/aggregate_per_tool.py` over the six 2026-09-05 runs (it reproduces 84.0% / 79.0%).
- Per-tool caveats: a case counts toward every tool it requires; only `get_prediction` (15 cases) and `get_local_explanation` (10) have a usable sample, all others have 1-3 cases and must be reported as anecdotal; no case covers `get_llm_opinion`; one case requires `explain_what_if`, a tool that no longer exists (what-if is `get_prediction` now), so report it as a historical scenario or exclude it; the `modality_scores` field in `score-summary.json` is an unweighted mean across runs and should not be quoted, recompute by scenario modality instead.

## Open items
- Author details and affiliations.
- DECIDED (2026-11-06): no new runs. Report the per-tool results as preliminary and qualitative: give numbers only for `get_prediction` (15 cases) and `get_local_explanation` (10 cases); describe the other tools by observed behaviour and case counts, never as rates. State that n is 1-3 for most tools, that a case counts toward every tool it requires, and that the numbers describe the pre-`create_agent` graph.
- Check that the cited items (SIMXAI EMNLP 2026, ECHO, KnowThySelf) are still accurate before the final bibliography.
