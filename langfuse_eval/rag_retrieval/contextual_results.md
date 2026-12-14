# Naive RAG to contextual hybrid RAG (retrieval only)

Same 123 questions as `ablation_results.md` (111 answerable), top 10, no reranker, bge-m3,
intervals are 95% bootstrap, p-values are paired sign-flip tests. LLM-drafted questions, 36 of 123
checked by an LLM, none by a human. Run 2026-12-08.

## Configurations (declared before the runs)

| Name | Parse | Chunker | Retriever |
|---|---|---|---|
| Naive | PDF text layer (pdfplumber) | fixed, 1000 chars, overlap 150 | dense |
| Structure hybrid | VLM | structure, 1000 chars | dense + BM25, RRF |
| Contextual hybrid | VLM | structure + LLM note per chunk (`contextual`) | dense + BM25, RRF |

The notes come from `qwen-3.8-27b` (one call per chunk, Anthropic's contextual-retrieval prompt),
the same model that drafted the questions. Chunk text is the section path, the note, then the
chunk. Contextual dense and BM25 use the same 1047 chunks as the structure scope.

## Results (answerable, n = 111)

| | R@1 | R@5 | R@10 | MRR | nDCG@10 |
|---|---|---|---|---|---|
| Naive | 0.473 | 0.748 | 0.842 [0.779, 0.897] | 0.655 | 0.680 |
| Structure hybrid | 0.523 | 0.815 | 0.919 [0.878, 0.955] | 0.705 | 0.733 |
| **Contextual hybrid** | **0.649** | **0.896** | **0.946** [0.914, 0.977] | **0.815** | **0.820** |
| Structure dense | 0.491 | 0.743 | 0.860 | 0.672 | 0.685 |
| Contextual dense | 0.676 | 0.860 | 0.923 | 0.826 | 0.814 |
| Contextual BM25 | 0.653 | 0.896 | 0.932 | 0.813 | 0.817 |

Paired differences (R@1, R@10, MRR, p):

- Naive to contextual hybrid: +0.176 (p 0.001), +0.104 [+0.050, +0.171] (p 0.002), +0.160 (p 0.0001).
- Naive to structure hybrid: R@10 +0.077 (p 0.023); R@1 and MRR not significant.
- Structure to contextual hybrid: +0.126 (p 0.004), +0.027 [-0.005, +0.063] (p 0.18), +0.111 (p 0.0001).
- Structure dense to contextual dense: +0.185 (p 0.0001), +0.063 (p 0.004), +0.154 (p 0.0001).

Reading: the contextual notes mainly raise ranking quality (R@1, MRR, nDCG). R@10 rises
0.919 to 0.946, but that step alone is not significant. By type, contextual hybrid R@5: factual
0.984 (naive 0.787), multi_section 0.800 (0.575), cross_document 0.458 (unchanged, 12 questions).

## Chunk size (structure chunker, hybrid, VLM parse, overlap 15% of size)

| Size (chars) | Chunks | R@1 | R@5 | R@10 | MRR |
|---|---|---|---|---|---|
| 500 | 2171 | 0.527 | 0.806 | 0.905 | 0.721 |
| 1000 | 1047 | 0.523 | 0.815 | 0.919 | 0.705 |
| 1500 | 709 | 0.545 | 0.829 | 0.928 | 0.727 |
| 2000 | 563 | 0.568 | 0.856 | 0.919 | 0.746 |

No size differs clearly from 1000 (not tested pairwise). Contextual was run at 1000 only.

## Caveats

- The naive baseline is a standard setup chosen for this comparison, not a tuned one. Its gap to the
  structure hybrid is modest (R@10 +0.077), so most of the gain over naive comes from contextual notes.
- This file reports every configuration run on 2026-12-08: naive, contextual (hybrid, dense, BM25) and
  the three extra chunk sizes. About ten comparisons are reported without correction, as in
  `ablation_results.md`; treat p between 0.01 and 0.05 as exploratory.
- The note writer and the question drafter are the same model, and the questions came from the same
  VLM markdown. A shared-model advantage cannot be ruled out; an independent question set would test it.
- Ingest cost: 1047 notes took about 22 minutes at concurrency 8 on the shared endpoint.
- Not run on MMDocRAG yet, and not run with generation scoring.
- Run names: `rag-retrieval__eval-vlm-contextual__{hybrid,dense,bm25}-none-k10__20261208-2244*`
  (each config was run twice by accident; results are identical), naive
  `rag-retrieval__eval-pdfplumber-fixed__dense-none-k10__20261208-221830`.
