# Milestone 1-4 Summary and Tech Stack

## Milestone 1: Model Upload + Basic Prediction
- Add model onboarding with `POST /upload` for `.pkl` + metadata.
- Implement model loader to deserialize and detect model type.
- Add first LangGraph tool: `get_prediction`.
- Add frontend upload UI and prediction tool card in chat.
- Outcome: users can upload a model and ask for predictions conversationally.

## Milestone 2: Core XAI Functions (Tabular)
- Implement SIMXAI core loop and all 11 tool functions.
- Build tabular XAI backends with SHAP, LIME, and DiCE.
- Add argument specs and validation (`function_spec`, `validator`).
- Expand graph to full flow: decide -> select_tool -> extract_args -> clarify -> execute -> respond.
- Add tool UI components in AssistantUI for explanations, metrics, and metadata.
- Outcome: complete conversational XAI for tabular models.

## Milestone 3: Multi-Modal Support
- Extend explainability to image and text modalities.
- Add image explainers (Grad-CAM, Integrated Gradients via Captum).
- Add text explainers (LIME text, attention-based highlights).
- Update model loader and tool dispatch for modality-aware routing.
- Add frontend visualizations for heatmaps and token-importance output.
- Outcome: one conversation layer for tabular, image, and text models.

## Milestone 4: Evaluation Suite + LiteLLM
- Build evaluation harness for parsing, faithfulness, and contextualization.
- Add multi-model evaluation loop for direct model-to-model comparison.
- Replace provider-specific branching with LiteLLM (`ChatLiteLLM`) and one model string (`AGENT_MODEL`).
- Update graph and eval endpoints to use same LiteLLM path via LangGraph SDK.
- Outcome: reproducible, model-agnostic evaluation and cleaner LLM backend design.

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
