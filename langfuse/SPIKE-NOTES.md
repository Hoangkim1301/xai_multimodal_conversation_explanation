# Langfuse spike notes

Run date: 2026-11-09. Langfuse server tag: 4.77.0 (local Compose stack). langfuse SDK: 5.2.0. langgraph: 1.2.0. langgraph-api: 0.10.0 (upgraded from 0.8.7 during the spike, see Decisions).

| Question | Result | Evidence |
|---|---|---|
| A. LangGraph server accepts the traced graph and produces traces | yes | After killing orphaned `multiprocessing.spawn` worker processes and upgrading langgraph-api 0.8.7 → 0.10.0, every server run produced a full trace: `xai_agent → prepare → agent → simxai_agent → model → ReasoningChatOpenAI (GENERATION)` plus `TurnContext`/`ToolSelectedEvents` chains (verified via Observations API v2). On langgraph-api 0.8.7 the bound callbacks never fired during server runs while the identical call worked in-process. |
| A2. Default session id of an unlabelled chat | none | Unlabeled traces carry `sessionId: ""`; the thread id is not used as the session. |
| B. Labels sent as run `metadata=` reach the trace | yes | `metadata={"langfuse_session_id": <label>}` made the label the `sessionId` of every observation on the trace (9 observations). |
| B. Labels sent inside `config={"metadata": ...}` reach the trace | yes | Identical result: label became the trace's `sessionId`. Both variants work; `metadata=` is the documented client path. |
| C. Unreachable Langfuse (closed port): chat still answers | yes | baseline 4.0–4.2 s, closed-port 4.2 s / 3.8 s; only a non-fatal `Failed to export spans batch due to timeout` OTel log; no stalls. |
| C2. Wrong secret key: chat still answers | yes | 3.4 s; OTel exporter logs non-fatal `Failed to export spans batch code: 401, reason: Unauthorized`. |
| D. Experiment run appears with its score | yes | `run_experiment` with local data printed `spike_answer_present: 1.000` and an experiment URL under project `simxai-eval`. |
| D2. Agent trace carries the experiment case id (metadata-key fallback) | yes | `find_in_observations(case_id)` → `status=200 found=True`; the agent trace's session carries the `eval_case_id`. |
| D3. Agent spans nested under the experiment trace | no | The agent run is a separate trace; the link is the shared case id (session), consistent with the SDK docs (experiment spans vs. application traces). Not visually inspected in the UI. |
| E. Judge endpoint: chat / structured output / tool calling / embeddings (bge-m3) | PASS / PASS / PASS / PASS | All four capabilities verified against the user-supplied endpoint; bge-m3 vector size 1024. |
| F. Template gallery | names: LLM-as-a-judge, Decision model (NEW), Code (scratch); Assign Input Topic, Detect Out-of-Scope Request, Judge on One Quality Criterion; Detect Chat Intent, Detect User Disagreement, Detect User Distress, Flag Out-of-Scope Request (+3 more in the 8-item chatbots group); Check Correctness, Check if Output Is an Exact Match (Code), Validate Keyword Overlap (Code), Check Answer Relevance; Classify Input Topic, Classify Input Language; Check Answer Groundedness, Check Context Precision, Check Context Recall; Detect PII Leakage, Check Rule Adherence, Detect Prompt Injection; Classify Engineering Task Type, Classify Coding Agent Usage per Department (24 total) | faithfulness / hallucination / Ragas-partnered template present: no. Closest are Check Answer Groundedness (faithfulness-like) and Check Answer Relevance. Nothing was saved (no LLM connection configured). |

## Decisions these results force

- **Labels**: send `metadata={"langfuse_session_id": ..., "langfuse_tags": [...]}` on every run; both `metadata=` and `config=` work, unlabeled runs get no session. The evaluation runner (Plan 3) must always label runs.
- **Trace linking**: the spec's fallback (shared case id via run metadata) works; agent traces stay separate from experiment traces.
- **Managed judges are viable** in principle (endpoint supports structured output + tool calling), but the gallery has no faithfulness template — the spec's Plan 4 path (ragas Faithfulness/AnswerRelevancy via SDK against the judge endpoint with bge-m3) remains the plan of record.
- **Environment fixes required for server-run tracing**:
  - Upgrade `langgraph-api` 0.8.7 → **0.10.0** (with `langgraph-cli` 0.4.42, `langgraph-runtime-inmem` 0.30.3). 0.10.0 is the newest release compatible with the project pin `langgraph-sdk>=0.3,<0.4` (0.14+ requires SDK ≥0.4.4; 0.13.x pins an `opentelemetry-exporter-prometheus` that conflicts with langfuse's OTel ≥1.45). `langgraph` stays 1.2.0, `langgraph-sdk` stays 0.3.15, `pip check` clean.
  - **Windows process hygiene**: stopping `langgraph dev` with `Stop-Process` leaves orphaned `multiprocessing.spawn` worker children that keep serving port 8123 with the old app. Always stop with `taskkill /PID <pid> /T /F`. This was the primary cause of the "no traces from server runs" confusion.
- **ClickHouse host-port remaps in `langfuse/compose.yaml`** (environment-specific, documented in the file): host `9000` is occupied by the corporate ZSATunnel service → native protocol mapped to `127.0.0.1:9100`; host `8123` is the SIMXAI LangGraph Server port → HTTP interface mapped to `127.0.0.1:9101`. Nothing inside the stack uses the host side.
- **Observations API v2**: the default field groups omit metadata; label lookups via raw `GET /api/public/v2/observations` work only because `sessionId` is included. Prefer the SDK with `fields="core,basic,io,metadata"` for metadata checks.
- `run_experiment`'s `result.format()` prints emoji — on Windows consoles set `PYTHONIOENCODING=utf-8`.
