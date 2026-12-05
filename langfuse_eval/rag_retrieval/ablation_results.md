# Retrieval ablation results (issue #255)

Retrieval only, no agent. Question set `rag_retrieval/questions.yaml`: 123 questions, 111 answerable
(factual 61, table 18, multi_section 20, cross_document 12) and 12 unanswerable.

**Verification: 36 of 123 questions were checked against the source PDFs by an LLM** (at the
user's request, 2026-12-05). This is not human verification. 28 of the 36 are answerable. The
verified-only tables are a sensitivity check, not the main result.

Full tables (Markdown exports, git-ignored): `langfuse_eval/results/rag_retrieval/` (`ladder.md`,
`leave_one_out.md`, `factorial.md`, `*_verified_only.md`, `pair_*.md`).

## Setup

- Corpus: 11 papers (SIMXAI and 10 related papers, `rag_retrieval/corpus.yaml`), parsed with the
  VLM (`eval-vlm-*`) or the PDF text layer (`eval-pdfplumber-structure`, 0 VLM calls).
- Embedder `bge-m3` (1024 dimensions) for dense and hybrid. Reranker `qwen3-reranker-0.6b` on the
  endpoint, reranking a pool of max(4 k, 20) = 40 candidates. RRF k = 60. top_k = 10 for every run.
- Chunkers: `structure` (by heading, 1047 rows for the VLM parse) and `fixed` (1000 characters,
  overlap 150, re-chunked from the same stored markdown; 949 rows).
- Scores per question: Recall@1/3/5/10, MRR, nDCG@1/3/5/10 (answerable only), scope leak and
  latency (all 123). Intervals: 95% percentile bootstrap, 1000 resamples, seed 20261205. Paired
  comparisons: second run minus first, exact or 10 000-sample sign-flip test, same seed.

## 1. One-factor ladder (VLM parse, structure chunker, k = 10)

Mean [95% bootstrap interval]. Latency is p50 in ms.

| Step | Retriever | R@1 | R@5 | R@10 | MRR | nDCG@10 | Scope leak | Latency p50 |
|---|---|---|---|---|---|---|---|---|
| 1 | dense | 0.491 [0.401, 0.577] | 0.743 [0.680, 0.815] | 0.860 [0.806, 0.910] | 0.672 [0.601, 0.739] | 0.685 [0.627, 0.743] | 0 | 152 |
| 2 | tsvector (keyword, `ts_rank`) | 0.356 [0.270, 0.437] | 0.707 [0.631, 0.779] | 0.806 [0.739, 0.869] | 0.554 [0.483, 0.627] | 0.595 [0.534, 0.659] | 0 | 130 |
| 3 | BM25 (pg_textsearch) | 0.527 [0.437, 0.613] | 0.793 [0.721, 0.860] | 0.869 [0.811, 0.923] | 0.690 [0.614, 0.755] | 0.717 [0.655, 0.775] | 0 | 35 |
| 4 | hybrid (dense + BM25, RRF) | 0.523 [0.428, 0.604] | 0.815 [0.752, 0.874] | **0.919** [0.878, 0.955] | **0.705** [0.634, 0.773] | **0.733** [0.676, 0.785] | 0 | 190 |
| 5 | hybrid + reranker | 0.203 [0.140, 0.275] | 0.644 [0.563, 0.725] | 0.806 [0.734, 0.869] | 0.434 [0.372, 0.503] | 0.504 [0.450, 0.561] | 0 | 1097 |

Latency is the retriever call only. Dense and hybrid include one query embedding call to the
endpoint; the reranker adds about 0.9 s per query.

Paired comparisons (second minus first, 111 answerable questions):

| Comparison | R@1 diff [95% CI], p | R@10 diff [95% CI], p | MRR diff [95% CI], p |
|---|---|---|---|
| tsvector to BM25 | +0.171 [+0.077, +0.266], 0.0005 | +0.063 [-0.005, +0.135], 0.10 | +0.136 [+0.060, +0.209], 0.0002 |
| dense to hybrid | +0.032 [-0.023, +0.090], 0.34 | +0.059 [+0.023, +0.104], 0.008 | +0.033 [-0.021, +0.083], 0.21 |
| hybrid to hybrid + reranker | -0.320 [-0.410, -0.225], 0.0001 | -0.113 [-0.180, -0.045], 0.003 | -0.271 [-0.344, -0.194], 0.0001 |
| dense to dense + reranker | -0.239 [-0.333, -0.140], 0.0002 | -0.068 [-0.144, +0.005], 0.09 | -0.219 [-0.296, -0.143], 0.0001 |

The reranker lowers the score at every cutoff. The candidate pool is not the limit: hybrid recall
over the pool is 0.928 at 10, 0.950 at 20 and 0.977 at 40 (diagnostic run, 111 answerable). The
reranker moves relevant chunks out of the top 10.

## 2. Leave-one-out (from the reranked hybrid, as specified)

| Configuration | R@1 | R@10 | MRR |
|---|---|---|---|
| Full: hybrid + reranker + structure | 0.203 [0.140, 0.275] | 0.806 [0.734, 0.869] | 0.434 [0.372, 0.503] |
| Drop reranker | 0.523 [0.428, 0.604] | 0.919 [0.878, 0.955] | 0.705 [0.634, 0.773] |
| Drop BM25 (dense + reranker) | 0.252 [0.180, 0.329] | 0.793 [0.721, 0.860] | 0.453 [0.387, 0.517] |
| Drop dense (BM25 + reranker) | 0.198 [0.135, 0.270] | 0.788 [0.716, 0.856] | 0.432 [0.367, 0.499] |
| Drop structure (hybrid + reranker + fixed) | 0.117 [0.063, 0.176] | 0.631 [0.545, 0.712] | 0.289 [0.228, 0.345] |

Dropping the reranker is the only change that helps (+0.11 R@10, +0.27 MRR). Dropping BM25 or
dense changes R@10 by about -0.01, and the intervals overlap. Because the reranker hurts, the best
configuration on these data is hybrid + structure without a reranker. Leave-one-out from that
configuration (drop BM25: dense R@10 0.860 and MRR 0.672; drop dense: BM25 R@10 0.869 and MRR
0.690; drop structure: hybrid fixed R@10 0.901 and MRR 0.668) uses the runs in sections 1 and 3.

## 3. Chunker and factorial (VLM parse, k = 10)

| Retriever | Reranker | Chunker | R@1 | R@5 | R@10 | MRR |
|---|---|---|---|---|---|---|
| dense | off | structure | 0.491 [0.401, 0.577] | 0.743 [0.680, 0.815] | 0.860 [0.806, 0.910] | 0.672 [0.601, 0.739] |
| dense | off | fixed | 0.414 [0.329, 0.491] | 0.734 [0.662, 0.811] | 0.851 [0.797, 0.901] | 0.621 [0.555, 0.688] |
| dense | on | structure | 0.252 [0.180, 0.329] | 0.676 [0.595, 0.757] | 0.793 [0.721, 0.860] | 0.453 [0.387, 0.517] |
| dense | on | fixed | 0.095 [0.045, 0.149] | 0.464 [0.378, 0.554] | 0.676 [0.595, 0.757] | 0.281 [0.224, 0.335] |
| hybrid | off | structure | 0.523 [0.428, 0.604] | 0.815 [0.752, 0.874] | 0.919 [0.878, 0.955] | 0.705 [0.634, 0.773] |
| hybrid | off | fixed | 0.473 [0.387, 0.554] | 0.833 [0.775, 0.887] | 0.901 [0.851, 0.941] | 0.668 [0.600, 0.732] |
| hybrid | on | structure | 0.203 [0.140, 0.275] | 0.644 [0.563, 0.725] | 0.806 [0.734, 0.869] | 0.434 [0.372, 0.503] |
| hybrid | on | fixed | 0.117 [0.063, 0.176] | 0.450 [0.365, 0.536] | 0.631 [0.545, 0.712] | 0.289 [0.228, 0.345] |

Paired comparisons (structure minus fixed; R@10 and MRR):

- Hybrid, reranked: R@10 +0.176 [+0.090, +0.270], p = 0.0004; MRR +0.146 [+0.076, +0.227], p = 0.0004.
- Hybrid, no reranker: R@10 +0.018 [-0.027, +0.059], p = 0.58; MRR +0.037 [-0.012, +0.090], p = 0.18.

Structure chunking helps only when the reranker is on. Without the reranker, the chunker makes no
clear difference.

Factorial reading: the reranker lowers R@10 in all four cells (by 0.07 to 0.27). Its loss is
largest with fixed chunks. Hybrid beats dense without a reranker (R@10 0.919 vs 0.860, p = 0.008)
and not with one (0.806 vs 0.793, p = 0.67).

## 4. Parser arm (structure chunker, PDF text layer vs VLM)

| Configuration | Parser | R@1 | R@10 | MRR |
|---|---|---|---|---|
| hybrid, no reranker | VLM | 0.523 [0.428, 0.604] | 0.919 [0.878, 0.955] | 0.705 [0.634, 0.773] |
| hybrid, no reranker | pdfplumber | 0.441 [0.356, 0.527] | 0.820 [0.757, 0.878] | 0.596 [0.521, 0.668] |
| hybrid + reranker | VLM | 0.203 [0.140, 0.275] | 0.806 [0.734, 0.869] | 0.434 [0.372, 0.503] |
| hybrid + reranker | pdfplumber | 0.108 [0.054, 0.162] | 0.613 [0.532, 0.689] | 0.283 [0.226, 0.340] |

Paired comparisons (pdfplumber minus VLM): hybrid, no reranker: R@10 -0.099 [-0.167, -0.040],
p = 0.005; MRR -0.109 [-0.193, -0.034], p = 0.007. Hybrid + reranker: R@10 -0.194
[-0.284, -0.104], p = 0.0001; MRR -0.151 [-0.241, -0.066], p = 0.0006. Text extraction without
the VLM costs recall. The pdfplumber ingest took 80 s with no VLM calls. The VLM ingest took 3538 s.

## 5. Per type (answerable, full set; R@5 and MRR as in the report)

| Type (n) | Dense | Tsvector | BM25 | Hybrid | Hybrid + reranker |
|---|---|---|---|---|---|
| factual (61) R@5 | 0.803 | 0.754 | 0.869 | 0.918 | 0.738 |
| table (18) R@5 | 0.833 | 0.833 | 0.944 | 0.944 | 0.667 |
| multi_section (20) R@5 | 0.600 | 0.650 | 0.775 | 0.650 | 0.475 |
| cross_document (12) R@5 | 0.542 | 0.375 | 0.208 | 0.375 | 0.417 |
| factual MRR | 0.658 | 0.601 | 0.756 | 0.744 | 0.437 |
| table MRR | 0.795 | 0.482 | 0.806 | 0.803 | 0.454 |
| multi_section MRR | 0.632 | 0.587 | 0.620 | 0.701 | 0.425 |
| cross_document MRR | 0.623 | 0.366 | 0.293 | 0.366 | 0.403 |

Cross-document questions reverse the ranking: dense is best and BM25 is worst. With 12 questions the
intervals are wide (cross_document R@5 for BM25 is 0.208 [0.083, 0.333]).

## 6. Verified-only sensitivity (28 answerable verified questions)

Ladder on the verified answerable questions (R@1, R@10, MRR):

| Retriever | R@1 | R@10 | MRR |
|---|---|---|---|
| dense | 0.464 [0.321, 0.625] | 0.875 [0.786, 0.946] | 0.735 [0.610, 0.857] |
| tsvector | 0.214 [0.089, 0.357] | 0.732 [0.607, 0.875] | 0.491 [0.369, 0.625] |
| BM25 | 0.536 [0.393, 0.696] | 0.875 [0.786, 0.964] | 0.755 [0.619, 0.885] |
| hybrid | 0.482 [0.339, 0.643] | 0.911 [0.839, 0.964] | 0.736 [0.609, 0.857] |
| hybrid + reranker | 0.196 [0.071, 0.339] | 0.768 [0.643, 0.875] | 0.454 [0.331, 0.573] |

The main pattern holds: the reranked hybrid is worst on R@1 and MRR, tsvector is the weakest
keyword retriever, and BM25 and hybrid are the strongest. The intervals are wider, with 28
questions.

## Caveats

- **Verification.** 36 of 123 questions were checked by an LLM against the PDF text (quotes
  matched to the pages; figure tables viewed as images). Nothing here is human-verified. The
  verified subset has 8 factual answerable questions out of 61.
- **Unanswerable questions** (12) have no gold spans, so they have no IR metrics. Only scope leak
  and latency are scored for them. Scope leak was 0 in every run.
- **Corpus and question sources.** Questions were drafted by an LLM. Gold spans come from code
  checks of the evidence quotes against the stored markdown, not from annotators. GEFA is the
  arXiv preprint 2308.09381 (the ICML 2025 paper is not on arXiv under its title). Two table
  questions were removed for VLM misreadings; other table questions drawn from figures may carry
  the same error.
- **One corpus, one embedder (bge-m3), one reranker (qwen3-reranker-0.6b), one k (10), RRF k 60.**
  The conclusions are for this setup. The reranker result in particular may depend on the model,
  its prompt template and the chunk length.
- **Reranker skips.** The reranker timeout was raised to 60 s (the default 5 s would skip silently).
  A re-check of all six reranked configurations (every question, same retrieval code) found one
  503 from the endpoint in the BM25 + reranker run; the other 737 reranked calls completed. Skips are not recorded as item scores yet, so a skipped
  item looks like a normal result. Its effect on the mean is at most 1/111 per metric.
- **Ingest time is not comparable.** The VLM scope took 3538 s (152 VLM calls). The fixed scope
  was a re-chunk of stored markdown (22 s, embedding only). The pdfplumber scope took 80 s with
  no VLM calls.
- **Latency** is measured on a shared endpoint and varies with its load. The p95 for the reranker
  is about 1.3 s.
- **Statistics.** Paired p-values are not corrected for the roughly 10 comparisons times 9 metrics
  reported. Treat p-values between 0.01 and 0.05 (for example dense to hybrid R@10, p = 0.008, and
  the pdfplumber vs VLM MRR, p = 0.007) as exploratory.
- **Pool diagnostic.** Hybrid recall at 10 from a 40-candidate fetch is 0.928, not the 0.919 of the
  run. The fused ranking depends on how many candidates each arm fetches (RRF over 40 versus 10).
- **Not run:** the `llm` reranker; parser × retriever × chunker in full (the parser arm uses the
  structure chunker only, with two retriever settings); the LLM answer generation.

## Runs

Scope `eval-vlm-structure` (VLM, structure): dense-none, tsvector-none, bm25-none, hybrid-none,
hybrid-endpoint, dense-endpoint, bm25-endpoint. Scope `eval-vlm-fixed` (VLM, fixed): dense-none,
dense-endpoint, hybrid-none, hybrid-endpoint. Scope `eval-pdfplumber-structure`: hybrid-none,
hybrid-endpoint. Each run is one Langfuse experiment named
`rag-retrieval__<scope>__<retriever>-<reranker>-k10__<stamp>` in `simxai/rag-retrieval`
(project `simxai-eval`).
