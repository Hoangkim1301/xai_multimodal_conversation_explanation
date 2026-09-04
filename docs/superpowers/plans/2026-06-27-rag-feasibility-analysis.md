# RAG Feasibility Analysis for XAI Conversational Agent

> **For agentic workers:** This is an analysis/research plan, not an implementation plan. It evaluates whether RAG (without vector DB) should be integrated into this XAI project.

**Goal:** Determine where RAG (metadata-based, no vector DB) can be applied in the XAI agent and whether it brings real advantages over the current architecture.

**Architecture:** Current system is a LangGraph agent with 11 XAI tools, a thin orchestration layer, and no retrieval mechanism. The LLM has zero visibility into model metadata, feature specs, or domain context.

---

## Executive Summary

**Verdict: YES, RAG brings significant advantages — but it should be scoped carefully.**

The current system has a critical gap: the LLM knows nothing about the model it's explaining. It can't tell users what features are available, what classes the model predicts, or what domain context applies. Metadata-based RAG (no vector DB needed) directly solves this.

**Recommended approach: Context Retrieval as a Tool** — a single new LangGraph tool that retrieves model-specific metadata and injects it into the LLM context. No vector database, no embeddings, no external services.

---

## Current Problem Analysis

### What the LLM Currently Sees

| Source | Content |
|--------|---------|
| `SYSTEM_PROMPT` | Generic XAI instructions (18 lines, static) |
| Tool descriptions | 11 function docstrings (from `@tool` decorators) |
| Conversation history | User messages + assistant responses + tool results |

### What the LLM Does NOT See (Critical Gap)

| Missing Information | Impact |
|---------------------|--------|
| `ModelMetadata` — algorithm, description, training notes | Can't explain model behavior in context |
| `DatasetMetadata` — features, classes, statistics | Can't help users construct valid `instance` dicts |
| `FeatureSpec` — names, types, ranges, descriptions | Users must guess feature names and valid values |
| `ModelRecord` — modality, class count, framework | Can't tell users what the model supports |
| Domain context — what the features mean clinically/financially | Explanations lack grounding |

### Current Limitation Example

```
User: "Why was this patient classified as high risk?"
LLM:  [calls get_prediction] → gets result
       [calls get_local_explanation] → gets SHAP values
       LLM: "The model classified this patient as high risk because of feature_3 (0.42)..."
```

The LLM doesn't know:
- What `feature_3` actually means (e.g., "cholesterol level")
- What valid values look like
- What the model's training domain was
- How to construct a follow-up instance query

---

## RAG Application Points (5 Areas)

### Area 1: Model Context Retrieval (HIGH VALUE)

**What:** Retrieve model metadata, feature specs, and domain context when the user asks about the model or when constructing tool arguments.

**How:** A new LangGraph tool `get_model_context()` that returns structured JSON from the in-memory `metadata.py` store.

**Current state:** Tool manifests exist but the LLM never sees model metadata. The `SYSTEM_PROMPT` is generic.

**RAG approach:** Metadata filtering on `model_id` → return feature list, classes, statistics.

**Implementation:**
- New tool: `src/agent/tools/context_retrieval/tool.py`
- Query: `metadata.get(active_model_id)` → serialize `FeatureSpec`, `DatasetMetadata`, `ModelMetadata`
- Inject into LLM context either as a tool result or as system prompt enrichment

**Advantage:** LLM can now say "The model uses features: age, glucose, BMI, blood pressure (all floats, ranges 0-100)... Let me explain why feature 'glucose' was important."

### Area 2: Instance History Retrieval (MEDIUM VALUE)

**What:** Retrieve previously uploaded instances and their prediction/explanation history.

**How:** Query `instance_store` by instance_id or by recency, return instance + past explanation summaries.

**Current state:** Instance store exists (`instance_store.py`, max 50 entries) but LLM has no way to know instances exist. User must remember and provide `instance_id` manually.

**RAG approach:** Metadata filter on `instance_id`, `modality`, `timestamp`.

**Implementation:**
- Extend existing tool or add new `get_instance_history()` tool
- Return: instance data + past prediction results + past explanation summaries
- Enables follow-up: "Tell me more about that last patient" → retrieves previous instance context

**Advantage:** Multi-turn conversations become coherent. Users don't need to re-specify instances.

### Area 3: XAI Method Documentation Retrieval (LOW-MEDIUM VALUE)

**What:** Retrieve documentation about XAI methods (SHAP, LIME, DiCE, Grad-CAM) when users ask "how does this work?"

**How:** Static JSON knowledge base of method descriptions, assumptions, limitations.

**Current state:** No method documentation. Users asking "how does SHAP work?" would get a generic LLM response (potentially outdated).

**RAG approach:** Keyword matching on method name → return structured method documentation.

**Implementation:**
- Static JSON files in `backend/src/xai/method_docs/` (SHAP.json, LIME.json, etc.)
- Tool: `get_method_documentation(method_name: str)`
- Content: description, assumptions, limitations, when to use, references

**Advantage:** Grounded, accurate method explanations. Reduces hallucination about XAI method properties.

### Area 4: Past Explanation Retrieval (MEDIUM VALUE)

**What:** Retrieve summaries of previous explanations in the conversation or across sessions.

**How:** Extract key information from ToolMessages (SHAP values, counterfactual summaries) and store as retrievable metadata.

**Current state:** Tool results exist in conversation history as ToolMessages, but no structured index. In long conversations, earlier results get lost.

**RAG approach:** Store explanation summaries with metadata (tool_name, instance_id, timestamp, key_findings).

**Implementation:**
- New module: `src/agent/explanation_store.py` (similar to `instance_store.py`)
- After each tool execution, extract and store summary
- Tool: `get_explanation_history(tool_name?, instance_id?)`
- Returns: list of past explanations with key findings

**Advantage:** Users can reference past explanations: "What did SHAP say about that instance earlier?" without scrolling through chat history.

### Area 5: Clarification Context Retrieval (LOW VALUE)

**What:** Retrieve past clarification interactions to avoid repeating the same clarifications.

**How:** Track when clarifications occurred, what was asked, what the user responded.

**Current state:** Clarification goes to END (dead end). No loop back. No memory of past clarifications.

**RAG approach:** Store clarification history, retrieve when similar ambiguity occurs.

**Implementation:**
- This is better solved by fixing the clarify→END loop (architecture fix) rather than RAG
- Could complement: retrieve past clarifications to personalize future clarification questions

**Advantage:** Minimal — the clarify loop fix is more impactful.

---

## Metadata-Based RAG Design (No Vector DB)

### Why No Vector DB Is Needed

| Aspect | Vector DB Approach | Metadata Approach (Recommended) |
|--------|-------------------|--------------------------------|
| Data volume | Thousands+ documents | ~50 instances, ~11 tools, ~1 model at a time |
| Query type | Semantic similarity | Exact match + filtering |
| Infrastructure | Embedding model + vector store | Python dict + JSON |
| Latency | Embedding computation + ANN search | Direct dict lookup |
| Complexity | High | Low |
| Accuracy | Probabilistic | Deterministic |

The project operates at a scale where vector search is overkill. Metadata filtering on `model_id`, `instance_id`, `tool_name`, `modality`, `timestamp` is sufficient and more reliable.

### Recommended Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    LangGraph Agent                       │
│                                                          │
│  User Query → Agent Node (LLM)                          │
│    │                                                     │
│    ├─ Tool Call: get_prediction(...)                    │
│    ├─ Tool Call: get_local_explanation(...)             │
│    ├─ Tool Call: get_model_context(...)  ← NEW          │
│    │     │                                               │
│    │     └─→ metadata.get(active_model_id)              │
│    │         → returns {features, classes, stats}       │
│    │                                                     │
│    ├─ Tool Call: get_instance_history(...) ← NEW        │
│    │     │                                               │
│    │     └─→ instance_store.get(instance_id)            │
│    │         → returns {data, past_predictions}         │
│    │                                                     │
│    └─→ LLM generates response with full context        │
│                                                          │
└─────────────────────────────────────────────────────────┘
```

### Data Sources for Metadata RAG

| Source | Location | What It Provides |
|--------|----------|-----------------|
| `ModelMetadata` | `models/metadata.py` | Algorithm, description, training notes, dataset info |
| `DatasetMetadata` | `models/metadata.py` | Features, classes, statistics (min/max/mean/std) |
| `FeatureSpec` | `models/metadata.py` | Per-feature: name, dtype, description, ranges |
| `ModelRecord` | `models/loader.py` | Model type, modality, class count, framework |
| `InstanceRecord` | `models/instance_store.py` | Uploaded instances with IDs, types, paths |
| `FUNCTION_SPECS` | `conv/function_spec.py` | Tool argument schemas |
| Tool manifests | `tools/*/manifest.json` | Tool descriptions, capabilities |
| Method docs | `xai/method_docs/*.json` (NEW) | SHAP/LIME/DiCE/Grad-CAM documentation |

---

## Advantages Summary

### What RAG Solves That Current Architecture Cannot

| Problem | Current State | With RAG |
|---------|--------------|----------|
| LLM doesn't know model features | Must guess or ask user | Retrieves full feature list with types/ranges |
| LLM can't construct valid instances | User must provide all values | Shows valid ranges, suggests values |
| No multi-turn instance memory | User re-specifies instance each time | Retrieves past instances and predictions |
| Generic method explanations | LLM hallucinates method properties | Grounded method documentation |
| Long conversation context loss | Early tool results forgotten | Structured explanation history |
| No domain context | Generic explanations | Feature descriptions with domain meaning |

### Quantifiable Benefits

1. **Reduced clarification turns**: LLM can validate arguments against feature specs before calling tools → fewer errors → fewer clarification dead-ends
2. **Better user experience**: Users see "The model has 8 features: age (float, 0-100), glucose (float, 40-300)..." instead of nothing
3. **Faithful explanations**: Method documentation grounds LLM responses in accurate XAI knowledge
4. **Session coherence**: Past predictions and explanations are retrievable across conversation turns
5. **Lower hallucination risk**: LLM operates on actual model metadata, not guesses

### What RAG Does NOT Solve

| Problem | Better Solution |
|---------|----------------|
| Clarify → END dead loop | Graph architecture fix (loop back to agent) |
| No streaming of tool results | Frontend streaming implementation |
| Single active model | Multi-model registry extension |
| Tabular-only counterfactuals | XAI method extension (not RAG) |
| Faithfulness evaluation | LLM-as-judge evaluation suite (Phase 4) |

---

## Implementation Priority

| Priority | Area | Effort | Impact |
|----------|------|--------|--------|
| P0 | Model Context Retrieval | 1 day | HIGH — solves biggest LLM blind spot |
| P1 | Instance History Retrieval | 1 day | MEDIUM — enables multi-turn coherence |
| P2 | XAI Method Documentation | 0.5 day | LOW-MEDIUM — grounded method explanations |
| P3 | Explanation History Store | 1 day | MEDIUM — session-level explanation memory |
| P4 | Clarification Context | Skip | LOW — better solved by graph fix |

**Recommended scope for MVP:** P0 + P1 (2 days total). These two provide the highest value with minimal infrastructure change.

---

## Risk Assessment

| Risk | Mitigation |
|------|-----------|
| LLM tool overload (too many tools) | Combine into 1-2 retrieval tools, not separate tools per source |
| Context window bloat | Limit metadata return size (top-N features, summary stats only) |
| Metadata staleness | Re-retrieve on each model activation (metadata is in-memory, fast) |
| Breaking tool call flow | New tools are additive, don't modify existing 11 tools |
| Layer boundary violation | Retrieval tools live in `agent/tools/`, access `models/` metadata — same as existing tools |

---

## Conclusion

**Metadata-based RAG is a natural fit for this project.** The current system has a fundamental blindness problem — the LLM operates without knowing what model it's explaining. RAG solves this with minimal infrastructure (no vector DB, no embeddings, just Python dicts + JSON).

The recommended approach is **2 new tools** (`get_model_context` and `get_instance_history`) that retrieve from existing in-memory stores. This is consistent with the project's architecture (tools are subdirectories with manifests) and requires no new dependencies.

**Next step:** If approved, create an implementation plan for P0 (Model Context Retrieval) + P1 (Instance History Retrieval).
