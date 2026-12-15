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

// UI-only entries: the LangGraph agent defines and runs these tools. The key is the tool name the
// agent emits; `type: "backend"` + `render` attaches a card to matching tool-call parts.
export const toolkit = defineToolkit({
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
