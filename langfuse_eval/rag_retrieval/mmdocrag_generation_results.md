# MMDocRAG generation results (issue #260, phase B)

**Superseded (not a phase B result).** These numbers are from the earlier flash run, which used the server evaluators `Check Answer Groundedness` and `Answer Relevance` (bound to `deepseek-v4.1-flash`) and RAGAS `AnswerCorrectness` for correctness. Phase B now uses the Langfuse gallery templates (Check Correctness, Check Answer Groundedness, Check Answer Relevance; v4.77.0) run in-process by `deepseek-v4-pro`, with RAGAS goal accuracy only on request and no noise metric. No gallery-judge results are in this file yet. LLM-judged, not human-checked; no judge calibration was run. A reply that does not start with a label is never counted as a pass.

Setup: the real agent (`qwen-3.8-27b`), RAG on, scope `eval-mmdocrag-vlm-structure` (VLM parse, structure chunker, 6 documents), hybrid retriever, top_k 10, reranker `none`. Gold answer: the MMDocRAG short answer. Subset: 24 of 72 questions, stratified by type (8 table, 8 multi_section, 8 factual; seed 260).

Cells are mean [95% bootstrap interval] (n = items that carry the score).

## Quality and citation metrics

| Metric | Judge | All | table | multi_section | factual |
|---|---|---|---|---|---|
| Correctness, RAGAS AnswerCorrectness (fallback) | `deepseek-v4.1-flash` | 0.25 [0.16, 0.34] (n=24) | 0.23 [0.10, 0.37] (n=8) | 0.20 [0.09, 0.32] (n=8) | 0.31 [0.12, 0.49] (n=8) |
| Faithfulness (Langfuse Check Answer Groundedness) | `deepseek-v4.1-flash` | 83.3% [66.7%, 95.8%] (n=24) | 75.0% [37.5%, 100.0%] (n=8) | 87.5% [62.5%, 100.0%] (n=8) | 87.5% [62.5%, 100.0%] (n=8) |
| Answer relevance (Langfuse Check Answer Relevance) | `deepseek-v4.1-flash` | 100.0% [100.0%, 100.0%] (n=21) | 100.0% [100.0%, 100.0%] (n=6) | 100.0% [100.0%, 100.0%] (n=7) | 100.0% [100.0%, 100.0%] (n=8) |
| Goal accuracy (RAGAS AgentGoalAccuracyWithoutReference) | `deepseek-v4.1-flash` | 79.2% [62.5%, 95.8%] (n=24) | 75.0% [37.5%, 100.0%] (n=8) | 75.0% [37.5%, 100.0%] (n=8) | 87.5% [62.5%, 100.0%] (n=8) |
| Citation precision | none | 100.0% [100.0%, 100.0%] (n=13) | 100.0% [100.0%, 100.0%] (n=3) | 100.0% [100.0%, 100.0%] (n=5) | 100.0% [100.0%, 100.0%] (n=5) |
| Citation gold precision | none | 96.2% [88.5%, 100.0%] (n=13) | 83.3% [50.0%, 100.0%] (n=3) | 100.0% [100.0%, 100.0%] (n=5) | 100.0% [100.0%, 100.0%] (n=5) |
| Citation recall | none | 54.2% [33.3%, 75.0%] (n=24) | 37.5% [12.5%, 75.0%] (n=8) | 62.5% [25.0%, 100.0%] (n=8) | 62.5% [25.0%, 87.5%] (n=8) |
| Citation name recall | none | 58.3% [37.5%, 79.2%] (n=24) | 50.0% [12.5%, 87.5%] (n=8) | 62.5% [25.0%, 87.5%] (n=8) | 62.5% [25.0%, 100.0%] (n=8) |
| Tool decision correct | none | 95.8% [87.5%, 100.0%] (n=24) | 100.0% [100.0%, 100.0%] (n=8) | 87.5% [62.5%, 100.0%] (n=8) | 100.0% [100.0%, 100.0%] (n=8) |
| Document/model distinction (no confusion) | none | 100.0% [100.0%, 100.0%] (n=24) | 100.0% [100.0%, 100.0%] (n=8) | 100.0% [100.0%, 100.0%] (n=8) | 100.0% [100.0%, 100.0%] (n=8) |
| False abstention (answerable items) | none | 0.0% [0.0%, 0.0%] (n=24) | 0.0% [0.0%, 0.0%] (n=8) | 0.0% [0.0%, 0.0%] (n=8) | 0.0% [0.0%, 0.0%] (n=8) |
| Abstention accuracy (unanswerable items) | none | n/a | n/a | n/a | n/a |

## Tokens and time per turn

| Metric | Mean | p50 | p95 | n |
|---|---|---|---|---|
| Input tokens (provider-reported, per turn) | 46353.71 | 25043.50 | 143926.15 | 24 |
| Output tokens (provider-reported, per turn) | 1903.25 | 1322.00 | 3884.35 | 24 |
| Tool-result tokens (estimate, chars/4, per turn) | 9654.65 | 5461.50 | 34302.51 | 24 |
| LLM calls per turn | 5.58 | 3.50 | 16.00 | 24 |
| Searches per turn | 7.04 | 4.00 | 24.85 | 24 |
| Retrieval seconds | 1.99 | 1.07 | 6.33 | 24 |
| Generation seconds (end-to-end minus retrieval) | 35.16 | 23.01 | 84.42 | 24 |
| End-to-end seconds | 37.15 | 23.93 | 90.14 | 24 |

Token counts are the provider's prompt and completion totals for the turn (all model calls). Tool-result tokens are an estimate (characters / 4), not a tokenizer count.
