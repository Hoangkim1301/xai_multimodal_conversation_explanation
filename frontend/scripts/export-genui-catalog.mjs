// Writes backend/src/genui/catalog.json from src/genui/catalog.js (docs/adr/0009).
// Run `npm run genui:export` after changing the catalog, and commit the result.
// `--check` exits with 1 when the committed file is out of date instead of writing it.
import { mkdirSync, readFileSync, writeFileSync, existsSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { createSpecTools } from "generative-frame/spec/tools";
import { formatSpecIssues, parseSpecStream, validateSpec } from "generative-frame/spec";
import { buildGenuiCatalog, CUSTOM_RULES, GUIDE_TOOL_NAME, HOST_API, TOOL_NAME } from "../src/genui/catalog.js";

const here = dirname(fileURLToPath(import.meta.url));
const out = resolve(here, "../../backend/src/genui/catalog.json");

const { catalog } = buildGenuiCatalog();
const tools = createSpecTools(catalog, { customRules: CUSTOM_RULES });
const renderSpec = tools[TOOL_NAME];

const components = {};
for (const [name, entry] of Object.entries(catalog.components)) {
  components[name] = {
    description: entry.description,
    props: catalog.propsSchema(name),
    slots: entry.slots ?? [],
    events: entry.events ?? [],
  };
}

// Cases for the Python validator: each is a spec and the issue codes validateSpec reports.
const GOLDEN_SPECS = {
  valid_card: {
    root: "c",
    elements: {
      c: { type: "Card", props: { title: "Hi" }, children: ["f"] },
      f: { type: "Fact", props: { label: "Accuracy", value: "0.91" } },
    },
    state: {},
  },
  unknown_type: { root: "a", elements: { a: { type: "Nope", props: {} } }, state: {} },
  missing_root: { root: "x", elements: { a: { type: "Divider", props: {} } }, state: {} },
  missing_child: {
    root: "c",
    elements: { c: { type: "Col", props: {}, children: ["gone"] } },
    state: {},
  },
  children_not_allowed: {
    root: "d",
    elements: { d: { type: "Divider", props: {}, children: ["t"] }, t: { type: "Text", props: { value: "x" } } },
    state: {},
  },
  cycle: {
    root: "a",
    elements: {
      a: { type: "Col", props: {}, children: ["b"] },
      b: { type: "Col", props: {}, children: ["a"] },
    },
    state: {},
  },
  unknown_event: {
    root: "b",
    elements: { b: { type: "Button", props: { label: "x" }, on: { hover: { action: "setState", params: { path: "/a", value: 1 } } } } },
    state: {},
  },
  unreachable: {
    root: "a",
    elements: { a: { type: "Divider", props: {} }, z: { type: "Divider", props: {} } },
    state: {},
  },
  invalid_props: {
    root: "c",
    elements: { c: { type: "Card", props: { padding: "wide" } } },
    state: {},
  },
  tool_result: {
    root: "t",
    elements: { t: { type: "ToolResult", props: { call_id: "call_1" } } },
    state: {},
  },
  tool_result_missing_id: {
    root: "t",
    elements: { t: { type: "ToolResult", props: {} } },
    state: {},
  },
};
const golden = Object.entries(GOLDEN_SPECS).map(([name, spec]) => {
  const { issues } = validateSpec(spec, catalog);
  return {
    name,
    spec,
    issues: issues.map((i) => ({ code: i.code, severity: i.severity, path: i.path })),
  };
});

// A patch stream the Python parser must read the same way.
const patchLines = [
  '{"op":"add","path":"/root","value":"c"}',
  '{"op":"add","path":"/elements/c","value":{"type":"Card","props":{"title":"Hi"},"children":["f"]}}',
  '{"op":"add","path":"/elements/f","value":{"type":"Fact","props":{"label":"A","value":"1"}}}',
].join("\n");
const goldenPatches = { source: patchLines, spec: parseSpecStream(patchLines, { mode: "jsonl" }).spec };

const data = {
  _generated: "by frontend/scripts/export-genui-catalog.mjs; do not edit by hand",
  tool: {
    name: TOOL_NAME,
    // The vocabulary's wording points at its own `read_me` tool; ours is `read_ui_guide`.
    description: renderSpec.description.replace(
      "Follow the spec guidance in the system prompt; only when it has none, load the `spec` module with read_me, if read_me offers one.",
      `Call ${GUIDE_TOOL_NAME} once per conversation before your first ${TOOL_NAME} and follow it.`,
    ),
    input_schema: renderSpec.inputSchema,
  },
  guide_tool: { name: GUIDE_TOOL_NAME },
  guide: catalog.prompt({ mode: "jsonl", customRules: CUSTOM_RULES, hostApi: HOST_API }),
  components,
  golden,
  golden_patches: goldenPatches,
  feedback_example: formatSpecIssues(
    validateSpec(GOLDEN_SPECS.unknown_type, catalog).issues,
  ),
};
const text = `${JSON.stringify(data, null, 1)}\n`;

if (process.argv.includes("--check")) {
  const current = existsSync(out) ? readFileSync(out, "utf8") : "";
  if (current !== text) {
    console.error("backend/src/genui/catalog.json is out of date: run `npm run genui:export`.");
    process.exit(1);
  }
  console.log("catalog.json is up to date");
} else {
  mkdirSync(dirname(out), { recursive: true });
  writeFileSync(out, text);
  console.log(`wrote ${out} (${text.length} chars, guide ${data.guide.length} chars)`);
}
