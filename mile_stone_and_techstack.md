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

## Milestone 4: Evaluation Suite + LiteLLM
- **Goal**: Measure system performance across different LLMs and remove provider lock-in.
- **LiteLLM**: Replace `if/else` provider logic with `ChatLiteLLM`, allowing model switching via the `AGENT_MODEL` env var (e.g., `gpt-4o`, `ollama/llama3.1`).
- **Eval Harness**: Build a test runner in `evaluation/` to measure:
  - **Parsing Accuracy**: Correctness of tool selection and argument extraction.
  - **Faithfulness**: Comparison of LLM responses against actual XAI outputs (LLM-as-judge).
  - **Contextualization**: Coherence and flow of multi-turn dialogues.
- **Outcome**: Reproducible, model-agnostic evaluation metrics for the thesis.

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
  - Milestones 0-3: `langchain-ollama` / `langchain-openai` for simple initial setup.
  - Milestone 4+: LiteLLM (`ChatLiteLLM`) for provider-agnostic routing and fair multi-model evaluation.
- **XAI libraries**: SHAP, LIME, DiCE, Captum for local/global explanations, counterfactuals, and multimodal explainability.
- **Testing**: pytest + httpx for reliable unit/API testing in Python workflows.
