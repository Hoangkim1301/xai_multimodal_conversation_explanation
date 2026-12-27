// The generative UI catalog: the one definition both sides share (docs/adr/0009).
//
// The frontend renders specs against it. `npm run genui:export` writes the same catalog, the
// tool declaration to backend/src/agent/tools/genui/catalog.json, which the Python
// `render_spec` tool validates against, and the guide to the generative-ui skill (SKILL.md). Keep this module free of JSX so Node can import it.
import { z } from "zod";
import { defaultGenerativeUILibrary } from "@assistant-ui/generative-ui/react";
import { toSpecCatalog } from "@assistant-ui/generative-ui/spec";

export const TOOL_NAME = "render_spec";
export const SKILL_NAME = "generative-ui";
export const SKILL_DESCRIPTION =
  "Build an interface from the app's components with render_spec. Use for comparisons, forms, dashboards and step lists.";
// First lines of the skill body, before the generated guide (docs/adr/0011).
export const SKILL_INTRO =
  "Generative UI: besides Markdown and the XAI tool cards you can show an interface built from the app's components. " +
  "Load this skill once in a conversation before your first render_spec. " +
  "Use Markdown for an answer read once, and render_spec for structured content the user scans or acts on: comparisons, forms, dashboards, step lists, or an explanation arranged around tool results. " +
  "Show what an XAI tool returned with a ToolResult element, never retype its numbers. " +
  "Add a short sentence of text next to the interface.";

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
