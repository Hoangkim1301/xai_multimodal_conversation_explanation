# Paper Configuration Record + Outline + Evidence Map

**Target**: xAI World Conference 2026 (xAI-2026), Late-Breaking Work & Demo track
**Venue constraints**: single PDF, max 8 pages incl. references; CEUR-WS.org style (LaTeX, `ceurart`);
EasyChair submission, track = "Late-breaking work and demos"; demo note required in EasyChair
"Notes by authors"; accepted → A0 portrait poster; proceedings via CEUR-WS.
**Deadline flag**: venue lists LBR/demo upload deadline 2026-03-15 (already past); confirm with
organizers which edition/round applies before submitting.

## Phase 0 — Configuration (locked)

| Item | Decision |
|---|---|
| Paper type | Demo + late-breaking work (system prototype with preliminary findings) |
| Discipline | XAI / conversational AI |
| Citation style | Numbered, CEUR-WS `thebibliography` |
| Language | English |
| Length budget | 8 pp: ~4.5 pp body (~3,000 words) + 1 figure + 5 tables (~1.5 pp) + ~2 pp references |
| Abstract | English only (venue convention overrides bilingual default) |
| Output | `paper.tex` (CEUR-WS preamble + article fallback), single-file `thebibliography` |
| Sources | Repo documents + in-repo SIMXAI paper (no systematic search needed at this length) |

## Contribution framing (integrity boundary)

SIMXAI — the conversational framework, Algorithm 1, the parsing/faithfulness/contextualization
suite, and the 30-participant user study — is **prior work** (Nguyen et al., EMNLP 2026) and is
cited, never re-claimed. This paper claims exactly three things:

1. **C1 — System**: complete, deployable, multimodal (tabular/text/image), multi-model
   implementation of the SIMXAI layer as a web application (10 data/model-agnostic functions,
   LangGraph + AssistantUI + FastAPI, Docker limited-user deployment).
2. **C2 — Evaluation harness**: external black-box observer with 38 canonical scenarios,
   70-pt deterministic trace scoring + optional 30-pt semantic layer, hard-failure release gates,
   per-turn diagnostics; read-only, no production instrumentation, no CoT access.
3. **C3 — Preliminary findings**: agent-LLM scale comparison (84.0% vs 79.0% deterministic,
   120b vs 20b over 33 executions), failure-mode taxonomy from the extreme gauntlet, and the
   release-gate vs diagnostic-score design lesson.

## Outline (Phase 2) with word budgets

| # | Section | Words | Key content |
|---|---------|------:|-------------|
| — | Abstract | 160 | framework, system, harness, headline numbers |
| 1 | Introduction | 450 | ConvXAI → GUS limits → SIMXAI (prior) → gap → contributions |
| 2 | Related Work | 300 | GUS agents; LLM-based agents (ECHO, KNOWTHYSELF); XAI method libs; agent-eval guidance |
| 3 | System | 950 | 3.1 architecture (Fig. 1); 3.2 function set (Table 1) + what-if decision; 3.3 modalities; 3.4 loop + routing; 3.5 deployment + safety |
| 4 | Evaluation Harness | 500 | 4.1 observer design; 4.2 scenario suites (Table 2); 4.3 scoring (Table 3); 4.4 gate-vs-diagnostic principle |
| 5 | Preliminary Findings | 500 | 5.1 setup; 5.2 scale comparison (Table 4); 5.3 failure taxonomy (Table 5); 5.4 discussion |
| 6 | Demonstration | 250 | on-site plan, acts, audience interaction |
| 7 | Limitations & Future Work | 180 | no user study here; deterministic-only; single-node; what-if merge; harness maturity |
| 8 | Conclusion | 120 | |

## Evidence map (Phase 3 claim → source)

| Claim | Source artifact |
|---|---|
| 10 core functions + `get_llm_opinion` = 11 registered tools; what-if via `get_prediction` | `AGENTS.md`, `README.md`, `evaluation/AGENTS.md` |
| Four layers, three independence boundaries, ports 8123/8001/5173 | `AGENTS.md` (Layered Architecture), `README.md` |
| 6-step loop; clarification as graph node (not while-loop) | `AGENTS.md` (Core Algorithm), `documents/plan/milestone3-part2-frontend-e2e.md` |
| Image input contract (letterbox, `preprocessing_applied`, overlay, rejection) | `AGENTS.md` (Image Input Contract), `README.md` |
| Eager-attention fallback for text under SDPA | `AGENTS.md` (Current State) |
| 38 scenarios: smoke 20 / diabetes 6 / agent-context 6 / extreme 6 | `evaluation/scenarios/All-test-cases.md`, `evaluation/scenarios/suites/*.yaml` |
| Scoring 70 = 20/15/15/10/10; semantic 30 = 15/10/5; thresholds 80/90; hard-failure override | `evaluation/README.md`, `docs/agent-evaluation-pipeline-report.md` |
| Model comparison: 120b 1940/2310 (84.0%), 20b 1825/2310 (79.0%); 21/33 vs 16/33 full; 12.15 s vs 26.14 s; per-suite rows; 3 cases 20b improved; both-failed set {009,015,025,029} | `evaluation/model-comparison-gpt-oss-120b-vs-20b.md` |
| Gauntlet 033: 0/70, per-turn assessments T1–T10 | `docs/agent-evaluation-pipeline-report.md` (run 2026-09-12) |
| Observer event set, SHA-256 trace reference, budget enforcement, alias normalization | `evaluation/AGENTS.md`, `evaluation/README.md` |
| Deployment: image-only compose, GHCR, 2 images/3 services, named volumes, single node | `AGENTS.md` (Image-only server deployment), `README.md` |
| Security: untrusted pickle, filename sanitization, model-scoped doc search, `/title` endpoint | `AGENTS.md`, `README.md` |
| SIMXAI framework facts, user study numbers (59.0→92.1%, 80% preference), related systems | `documents/project_description_and_sseed_paper/simXAI.md` |

## Reference verification (Phase 5a) — DONE

All references from the in-repo SIMXAI paper's reference list (verbatim, author
lists re-checked against simXAI.md during drafting) **plus**:
- Ribeiro, Singh, Guestrin, KDD 2016 (LIME) — verified, DOI 10.1145/2939672.2939778
- Selvaraju et al., ICCV 2017 (Grad-CAM), pp. 618–626 — verified (openaccess.thecvf.com)
- Hedström et al., JMLR 24(34):1–11, 2023 (Quantus) — verified
  (jmlr.org/papers/v24/22-0142.html). **Correction during drafting**: the
  earlier note said "Doshi et al." — the JMLR paper's first author is Anna
  Hedström (paper id 22-0142, issue 34, pp. 1–11).

No other external citations are used. During the 8-page reduction three
additionally verified refs were dropped with their cite sites (Liao et al.
2022 human-centered AI, Hedström et al. Quantus, Google ADK); the remaining
19 are all from the list above. Audit script: `paper/audit_paper.py`
(run from repo root: `python -I paper/audit_paper.py`). Final run: 19 cites
= 19 bibitems, all checks passed, prose ~2,469 words.

## Phase 6 self-review — DONE (1 loop)

Corrections applied after re-verification against primary artifacts
(model-comparison doc, gauntlet case.json, suite YAMLs, simXAI.md):
- GUS expansion fixed to "genius user systems".
- Quantus bibitem replaced with the verified Hedström et al. entry.
- Clarification-weakness claim corrected: the 20B model executed before the
  required clarification in **three** scenarios (012, 019, 031) where the 120B
  model earned full credit; the gauntlet run does not record its agent model,
  so no "at both scales" claim is made for it.
- Gauntlet failure rows re-verified turn-by-turn from case.json:
  contradictory-age execution (52 vs 48) at the expected-clarification turn;
  contrastive "why not" answered by prediction/local-explanation calls; image
  turn routed to a model not matching the scenario's expected entry (flagged
  as partly a scenario alias-configuration artifact — grounding expects the
  CIFAR label "bird" while routing expects alias "heart-risk"); punctuation
  artifact = trailing-period exact-string mismatch; error-boundary turn =
  empty instance on the final counterfactual call plus a missing expected
  error payload.
- Execution counts: 38 scenarios → 39 executions (case 017 is designed to run
  twice, "parallel repetitions isolate image ownership"); the 2026-09-05
  comparison run = 33 executions (smoke 21 + agent-context 6 + diabetes 6).
- ECHO quote fragment verified verbatim against simXAI.md's quotation.
- Implementation claims (tree SHAP vs kernel SHAP, LIME-for-text,
  eager-attention fallback) verified against `backend/src/xai` code.

## Open items for the authors

1. Author names / affiliations / emails (placeholder block in `paper.tex`,
   marked with a TODO comment).
2. Confirm the applicable LBR/demo deadline round (venue lists 2026-03-15, past).
3. Camera-ready: download the official CEUR-WS template zip (ceur.org/templates) and re-apply
   the preamble; body is 1:1 portable. The default preamble in `paper.tex` is a
   self-contained `article` fallback. No LaTeX toolchain on the dev machine,
   so the PDF is compiled via the `texlive/texlive` Docker image:
   `docker run --rm -v <paper dir>:/work -w /work texlive/texlive:latest
   bash -c "pdflatex -interaction=nonstopmode paper.tex && pdflatex
   -interaction=nonstopmode paper.tex"` (prefix `MSYS_NO_PATHCONV=1` in
   Git Bash; page PNGs via Ghostscript `gs ... -sDEVICE=png16m -r80`).
4. EasyChair: paste `NOTES_BY_AUTHORS.md` into the Notes-by-authors field.

## Status (2026-10-13)

- Phase 4 draft: **complete** — `paper/paper.tex` (~2,469-word body, 1 TikZ
  figure, 5 tables, 19 references).
- Phase 5 (citations + abstract): **complete** — audit clean, all references
  verified; abstract is English-only per venue convention.
- Phase 6 (self-review): **complete** — 1 loop, corrections recorded above.
- Phase 7 (formatting): **PDF at the 8-page venue cap** — `paper/paper.pdf`
  (8 pp incl. references, 0 undefined refs) compiled 2026-10-13 via Docker
  TeX Live; pending authors' author list + CEUR-WS template swap at
  camera-ready.
