// The generative UI catalog: the one definition both sides share (docs/adr/0009).
//
// The frontend renders specs against it. `npm run genui:export` writes the same catalog, the
// tool declaration and the model guidance to backend/src/genui/catalog.json, which the Python
// `render_spec` tool validates against. Keep this module free of JSX so Node can import it.
import { z } from "zod";
import { defaultGenerativeUILibrary } from "@assistant-ui/generative-ui/react";
import { toSpecCatalog } from "@assistant-ui/generative-ui/spec";

export const TOOL_NAME = "render_spec";
export const GUIDE_TOOL_NAME = "read_ui_guide";

// Rules appended to the vocabulary's own composing rules (tool description and guide).
export const CUSTOM_RULES = [
  "Numbers, labels, images and explanations that an XAI tool returned must not be retyped: " +
    "show them with a `ToolResult` element that names the tool call, and write only layout and " +
    "your own wording around it.",
  "Use `Image` only for a URL a tool returned, never one you write yourself.",
  "Do not use `Diagram` or `Map`: this app does not draw them. Use `Steps`, `Timeline` or " +
    "`Table` instead.",
  "A `Button` may send a follow-up with the built-in `sendMessage` action " +
    "(`{ text }`): the text goes to the chat as a new user message.",
];

// A custom component: draws the registered tool card of an earlier tool call (see
// ToolResultElement.jsx). `render` is supplied by the browser build and is not needed to
// export the catalog.
export function toolResultComponent(render = () => null) {
  return {
    description:
      "The card of an earlier XAI tool call, drawn by the app with the tool's own result " +
      "(a prediction, an explanation, a counterfactual table, a model summary). Use it whenever " +
      "the answer shows what an XAI tool returned. `call_id` is the `id` of that tool call, " +
      "from this conversation. It takes no children.",
    properties: z.object({
      call_id: z.string().describe("The id of the tool call whose card to show."),
    }),
    events: [],
    slots: [],
    render,
  };
}

export function buildGenuiLibrary(renderToolResult) {
  return { ...defaultGenerativeUILibrary, ToolResult: toolResultComponent(renderToolResult) };
}

// `imageOrigins: []` allows no vocabulary image origin at all: the model chooses image URLs, and
// a rendered image sends its URL (and so its query) to that server.
export function buildGenuiCatalog(renderToolResult) {
  return toSpecCatalog(buildGenuiLibrary(renderToolResult), { actions: {}, imageOrigins: [] });
}

// Host actions the app handles itself. The guide only describes `sendMessage`.
export const HOST_API = { prompt: true };
