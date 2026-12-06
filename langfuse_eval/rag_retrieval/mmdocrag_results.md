# MMDocRAG retrieval results (issue #260, phase A)

Retrieval only, no agent, single query per question. Benchmark: MMDocRAG (Dong et al., 2025,
arXiv 2505.16470; dataset `MMDocIR/MMDocRAG`, Apache-2.0). Phase B (generation scoring) is not
part of this file.

**Caveat on the gold.** The labels are the benchmark's gold quotes mapped to PDF pages. They were
not checked by this project, and nothing here is human-verified. An LLM judge is not used in
phase A.

## Setup

- Sample: 72 questions from `evaluation_15.jsonl` (2,000 rows), seed 260, drawn by
  `simxai-langfuse-eval mmdocrag sample`. Six documents, 178 pages in all.
  Types: table 39, multi_section 25, factual 8. Each question has 1 to 6 gold page spans.
- Corpus: the six PDFs, parsed with the VLM (`eval-mmdocrag-vlm-structure`, parser `vlm`,
  chunker `structure`). Index: 477 chunks, `bge-m3` embeddings (1024 dimensions).
- Runs: `rag-retrieval run`, top 10, RRF k = 60. Reranker `qwen3-reranker-0.6b` on the endpoint,
  candidate pool max(4 k, 20), timeout 60 s.
- Intervals: mean with a 95% percentile bootstrap (1000 resamples, seed 20261205). Over the 72
  answerable questions, so no unanswerable items.
- Mapping rule: each distinct gold page is one span (document = PDF file, pages = PDF page
  number, which is `page_id + 1`). A chunk matches a span when it comes from that file and its
  page range overlaps the span. Recall@k, MRR, nDCG and scope leak are the existing functions.
  No section gold.

## VLM cost: estimate and actual

- Estimate before the ingest: 178 pages x 19.9 s per page = 59.0 min (budget 60 min), from the
  corpus ingest of 3538 s over 178 pages (ablation section 4, #255).
- Actual: 581 s wall time, 178 VLM calls, 477 chunks. That is about 3.3 s per page, roughly six
  times faster than the estimate. The corpus rate is probably not representative of this endpoint
  load, so the estimate is conservative.

## Retrieval results (72 questions)

Cells: mean [95% bootstrap interval]. Latency is the retriever call only.

| Metric | dense | bm25 | hybrid | hybrid + reranker |
|---|---|---|---|---|
| Recall@1 | 0.427 [0.350, 0.507] | 0.474 [0.392, 0.554] | 0.444 [0.359, 0.524] | 0.157 [0.096, 0.227] |
| Recall@3 | 0.668 [0.594, 0.745] | 0.701 [0.620, 0.777] | 0.711 [0.634, 0.783] | 0.325 [0.246, 0.411] |
| Recall@5 | 0.772 [0.707, 0.841] | 0.745 [0.672, 0.816] | 0.784 [0.712, 0.844] | 0.431 [0.339, 0.516] |
| Recall@10 | 0.890 [0.826, 0.940] | 0.858 [0.796, 0.914] | 0.892 [0.846, 0.935] | 0.673 [0.591, 0.751] |
| MRR (@10) | 0.823 [0.755, 0.889] | 0.839 [0.770, 0.908] | 0.830 [0.761, 0.896] | 0.439 [0.357, 0.527] |
| nDCG@1 | 0.722 [0.625, 0.819] | 0.778 [0.694, 0.875] | 0.736 [0.639, 0.833] | 0.278 [0.181, 0.389] |
| nDCG@3 | 0.677 [0.611, 0.747] | 0.730 [0.657, 0.803] | 0.715 [0.647, 0.782] | 0.298 [0.228, 0.375] |
| nDCG@5 | 0.707 [0.645, 0.771] | 0.732 [0.664, 0.800] | 0.729 [0.662, 0.792] | 0.337 [0.270, 0.409] |
| nDCG@10 | 0.758 [0.703, 0.813] | 0.780 [0.717, 0.839] | 0.772 [0.712, 0.827] | 0.433 [0.370, 0.497] |
| Scope leak | 0 | 0 | 0 | 0 |
| Latency p50 / p95 (ms) | 142 / 255 | 33 / 55 | 187 / 270 | 1147 / 3194 |

Recall@5 by type (n: factual 8, table 39, multi_section 25):

| Type | dense | bm25 | hybrid | hybrid + reranker |
|---|---|---|---|---|
| factual | 0.875 [0.625, 1.000] | 0.750 [0.497, 1.000] | 0.750 [0.497, 1.000] | 0.250 [0.000, 0.500] |
| table | 0.809 [0.712, 0.899] | 0.770 [0.665, 0.863] | 0.828 [0.741, 0.907] | 0.506 [0.372, 0.637] |
| multi_section | 0.680 [0.572, 0.779] | 0.705 [0.601, 0.813] | 0.725 [0.636, 0.820] | 0.372 [0.268, 0.480] |

Run names (Langfuse experiments, dataset `simxai/rag-retrieval-mmdocrag`):
`rag-retrieval__eval-mmdocrag-vlm-structure__{dense-none-k10__20261206-114438,
bm25-none-k10__20261206-114515, hybrid-none-k10__20261206-114535,
hybrid-endpoint-k10__20261206-114606}`.

## Reading

- Without the reranker the four retrievers are close. Their intervals overlap at every cutoff
  with 72 questions, so no ordering is established. Hybrid is nominally best at Recall@10 and
  BM25 at Recall@1 and MRR.
- The reranker lowers every metric, by 0.2 at Recall@10 and about 0.4 at MRR. The same pattern
  holds for the SIMXAI corpus (`ablation_results.md`, section 1), so this is not a one-corpus
  artefact.
- Scope leak is 0 everywhere, as expected with one scope.

## Doubts

- Gold is page-level (a whole page counts as the match), so a chunk on the right page scores even
  if it does not hold the evidence. This is lenient for the table and figure questions.
- Only 8 factual questions. The factual row has very wide intervals and is not a finding.
- The sample is 6 documents (one of them 112 pages, which takes most of the page budget), so the
  corpus is small and easier than the full benchmark. Other seeds draw 22 to 94 questions.
- The reranker row was run with `RAG_RERANKER_TIMEOUT_S` 60 s. The backend's per-item skip mode
  was not inspected for this run; the latency (p50 1.1 s) shows the call ran.
- The run description says "0 of 72 questions verified (checked against the PDFs by an LLM ...)".
  The 0 is correct; the rest of that wording is a fixed string in the harness and does not apply.

## Licence and citation

- MMDocRAG: Apache-2.0 (Hugging Face dataset card). Cite: K. Dong, Y. Chang, S. Huang, Y. Wang,
  R. Tang, Y. Liu, "Benchmarking Retrieval-Augmented Multimodal Generation for Document Question
  Answering", arXiv:2505.16470, 2025.
- The dataset, the PDFs, the questions file and the ingest copies are git-ignored under
  `langfuse_eval/rag_retrieval/mmdocrag-data/` and are not in this repository.
