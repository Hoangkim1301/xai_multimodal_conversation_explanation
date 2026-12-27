import { createElement, lazy, Suspense } from "react";
import { defineToolkit } from "@assistant-ui/react";
import PredictionCard from "./components/Explanation/PredictionCard";
import LlmOpinionCard from "./components/Explanation/LlmOpinionCard";
import LocalExplanation from "./components/Explanation/LocalExplanation";
import GlobalExplanation from "./components/Explanation/GlobalExplanation";
import CounterfactualTable from "./components/Explanation/CounterfactualTable";
import WhyNotExplanation from "./components/Explanation/WhyNotExplanation";
import HowToStillCard from "./components/Explanation/HowToStillCard";
import PerformanceMetrics from "./components/Explanation/PerformanceMetrics";
import ModelInfoCard from "./components/Explanation/ModelInfoCard";
import DataInfoCard from "./components/Explanation/DataInfoCard";
import OutputInfoCard from "./components/Explanation/OutputInfoCard";

// Generative UI (docs/adr/0009): the `render_spec` tool exists only when the backend plugin is on
// (GENUI_ENABLED). The renderer and its libraries are a separate chunk that loads on the first
// render_spec call, so with the plugin off nothing of it is requested.
const RenderSpecView = lazy(() =>
  import("./genui/RenderSpecCard").then((module) => ({ default: module.default.render })),
);
const RenderSpecToolUI = {
  type: "backend",
  render: (props) =>
    createElement(Suspense, { fallback: null }, createElement(RenderSpecView, props)),
};

// Widgets (docs/adr/0010 phase 3): `build_widget` and `edit_widget` exist only with
// GENUI_WIDGETS_ENABLED. The card and the sandbox frame load on the first widget call.
const WidgetView = lazy(() =>
  import("./genui/WidgetCard").then((module) => ({ default: module.default.render })),
);
const WidgetToolUI = {
  type: "backend",
  render: (props) => createElement(Suspense, { fallback: null }, createElement(WidgetView, props)),
};

// UI-only entries: the LangGraph agent defines and runs these tools. The key is the tool name the
// agent emits; `type: "backend"` + `render` attaches a card to matching tool-call parts.
export const toolkit = defineToolkit({
  render_spec: RenderSpecToolUI,
  get_prediction: PredictionCard,
  get_llm_opinion: LlmOpinionCard,
  get_local_explanation: LocalExplanation,
  get_global_explanation: GlobalExplanation,
  explain_how_to_be_that: CounterfactualTable,
  explain_why_not: WhyNotExplanation,
  explain_how_to_still_be_this: HowToStillCard,
  get_model_performance: PerformanceMetrics,
  get_model_information: ModelInfoCard,
  get_data_information: DataInfoCard,
  get_output_information: OutputInfoCard,
});

// Document RAG is an optional plugin: its entry is added only once the plugin module is loaded.
export function withRagTool(base, SearchDocuments) {
  return defineToolkit({ ...base, search_documents: SearchDocuments });
}
