# Milestone 0-5 Summary and Tech Stack

## Milestone 0: Working Prototype
- **Goal**: Establish the end-to-end streaming pipeline before adding XAI complexity.
- **Backend**: Setup LangGraph Server (`langgraph dev`) on port 8123 and FastAPI on port 8000.
- **Graph**: Implement a minimal LangGraph graph with a single LLM node and `MemorySaver` checkpointer for conversation persistence.
- **Frontend**: Integrate AssistantUI (`<Thread />`) using `@langchain/langgraph-sdk` for native SSE communication.
- **Outcome**: Validated "Browser → LangGraph Server → LLM → Frontend" loop.

## Milestone 1: Model Upload + Basic Prediction
- **Goal**: Enable model ingestion and a first "vertical slice" of tool usage.
- **Onboarding**: Implement `POST /upload` for `.pkl` files and JSON metadata with size/type validation.
- **Registry**: Build a model loader and registry (`registry.json`) to manage and activate uploaded classifiers.
- **Tooling**: Implement the first of 11 tools: `get_prediction` to query the active model.
- **UI**: Create `ModelUpload` panel and `PredictionCard` for structured tool output in chat.
- **Outcome**: Users can upload a model and receive structured predictions conversationally.

## Milestone 2: Core XAI Functions (Tabular)
- **Goal**: Fully implement the SIMXAI algorithmic loop for tabular data.
- **SIMXAI Logic**: Implement the 6-step loop in `conv/algorithm.py` (Decide → Select → Extract → Clarify → Execute → Respond).
- **XAI Backends**: Build tabular explainers using SHAP (Tree/Kernel), LIME, and DiCE (Counterfactuals).
- **Tooling**: Implement all 11 function specs in `conv/function_spec.py` and wrap them as LangGraph tools.
- **UI**: Develop specialized AssistantUI components: `ShapExplanation` (Plotly charts), `CounterfactualTable`, and `PerformanceMetrics`.
- **Outcome**: Complete conversational XAI interface for tabular data, including clarification loops.

## Milestone 3: Multi-Modal Support
- **Goal**: Extend the agent to handle image and text-based classifiers.
- **Image XAI**: Implement Grad-CAM and Integrated Gradients via Captum in `xai/image.py`.
- **Text XAI**: Implement LIME for text and attention-weight extraction in `xai/text.py`.
- **Routing**: Update the model loader to detect PyTorch/TF modalities and implement modality-aware tool dispatching.
- **UI**: Add heatmap overlays for images and token-importance highlighting for text explanations.
- **Outcome**: A unified conversation layer supporting tabular, image, and text models.

## Milestone 4: Model Intelligence + Evaluation Suite
- **Goal**: Fix multi-model management gaps from M3 and implement the SIMXAI evaluation framework to measure parsing, faithfulness, and contextualization.
- **Split into two parts**: Part 1 closes model-discovery/disambiguation gaps; Part 2 builds the evaluation harness.

### Part 1 — Model Intelligence
- **Problem**: After M3, the agent silently uses whatever model was last uploaded when multiple are registered. There is no tool to list models, no tool to switch models, and no disambiguation when multiple models share the same modality.
- **`list_models` tool**: Wraps `loader.get_all()` — returns all registered models with `model_id`, `name`, `modality`, `framework`, `is_active`. The agent calls this to discover what is loaded.
- **`set_active_model` tool**: Wraps `loader.set_active(model_id)` — lets the agent switch context when the user picks a model or the agent infers from modality mismatch.
- **Graph disambiguation**: A modality-mismatch check before tool dispatch — if the active model's modality doesn't match the query's implied modality, or multiple models of the same modality are registered, the existing `clarify` branch triggers: "Found 3 image models (A, B, C). Which one should I use?"
- **System prompt update**: Guides the LLM to call `list_models` after multi-model uploads and `set_active_model` after user picks one.
- **Frontend sidebar**: Displays all registered models with modality badges and an "activate" button (REST, not agent channel).
- **Outcome**: Agent correctly handles multi-model scenarios — no silent wrong-model usage.

### Part 2 — Evaluation Suite
- **Eval Harness**: Build a test runner in `evaluation/` to measure:
  - **Parsing Accuracy**: Correctness of tool selection and argument extraction (target ≥86% single-turn, ≥88% multi-turn, ≥92.5% dialogue-level).
  - **Faithfulness**: Comparison of LLM responses against actual XAI outputs via LLM-as-judge (target ≥91%).
  - **Contextualization**: Coherence and flow of multi-turn dialogues (target ≥90%).
- **Outcome**: Reproducible evaluation metrics for the thesis using the existing LLM backend.

## Milestone 5: Polish & Production Readiness
- **Goal**: Transform the research prototype into a stable, deployable system.
- **Hardening**: Implement global error handling, timeout management, and caching for expensive XAI computations.
- **Deployment**: Create a `docker-compose.yml` orchestrating the Frontend, FastAPI, LangGraph Server, and Ollama.
- **Documentation**: Finalize the User Guide, API documentation, and system architecture diagrams.
- **Validation**: Conduct an optional user study using the BUS-11 scale to evaluate usability.
- **Outcome**: Production-quality system ready for thesis submission and clinic deployment.

## Chosen Tech Stack and Why
- **AssistantUI (`@assistant-ui/react`, `@assistant-ui/react-langgraph`)**: native LangGraph integration, rapid chat UI development, and tool rendering support.
- **React + Vite + Tailwind CSS**: fast iteration, simple frontend architecture, and maintainable styling.
- **LangGraph Server (`langgraph-cli[inmem]`) + LangGraph SDK**: built-in thread/run streaming protocol; avoids custom SSE route complexity.
- **FastAPI + Uvicorn**: lightweight async API for non-agent endpoints (`/upload`, `/health`, `/explain` eval).
- **LLM layer**:
  - All milestones: `langchain-ollama` / `langchain-openai` via `_create_llm()` in `nodes.py`.
- **XAI libraries**: SHAP, LIME, DiCE, Captum for local/global explanations, counterfactuals, and multimodal explainability.
- **Testing**: pytest + httpx for reliable unit/API testing in Python workflows.
