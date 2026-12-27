// Writes backend/src/agent/tools/genui/catalog.json and backend/src/agent/skills/generative-ui/
// SKILL.md from src/genui/catalog.js (docs/adr/0009, 0011).
// Run `npm run genui:export` after changing the catalog, and commit both files.
// `--check` exits with 1 when a committed file is out of date instead of writing it.
import { mkdirSync, readFileSync, writeFileSync, existsSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { createSpecTools } from "generative-frame/spec/tools";
import { formatSpecIssues, parseSpecStream, validateSpec } from "generative-frame/spec";
import {
  buildGenuiCatalog,
  CUSTOM_RULES,
  HOST_API,
  SKILL_DESCRIPTION,
  SKILL_INTRO,
  SKILL_NAME,
  TOOL_NAME,
} from "../src/genui/catalog.js";

const here = dirname(fileURLToPath(import.meta.url));
const out = resolve(here, "../../backend/src/agent/tools/genui/catalog.json");
const skillOut = resolve(here, "../../backend/src/agent/skills/generative-ui/SKILL.md");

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
    // The vocabulary's wording points at its own `read_me` tool; ours is the generative-ui skill.
    description: renderSpec.description.replace(
      "Follow the spec guidance in the system prompt; only when it has none, load the `spec` module with read_me, if read_me offers one.",
      `Load the ${SKILL_NAME} skill with load_skill once per conversation before your first ${TOOL_NAME} and follow it.`,
    ),
    input_schema: renderSpec.inputSchema,
  },
  components,
  golden,
  golden_patches: goldenPatches,
  feedback_example: formatSpecIssues(
    validateSpec(GOLDEN_SPECS.unknown_type, catalog).issues,
  ),
};
const text = `${JSON.stringify(data, null, 1)}\n`;

// The guide is the body of the generative-ui skill (docs/adr/0011); load_skill returns it.
const guide = catalog.prompt({ mode: "jsonl", customRules: CUSTOM_RULES, hostApi: HOST_API });
const skillText = `---
name: ${SKILL_NAME}
description: ${SKILL_DESCRIPTION}
requires_tools: [${TOOL_NAME}]
---
${SKILL_INTRO}

${guide}
`;

const files = [
  [out, text, "backend/src/agent/tools/genui/catalog.json"],
  [skillOut, skillText, "backend/src/agent/skills/generative-ui/SKILL.md"],
];

if (process.argv.includes("--check")) {
  const stale = files.filter(([path, want]) => (existsSync(path) ? readFileSync(path, "utf8").replace(/\r\n/g, "\n") : "") !== want);
  if (stale.length) {
    console.error(`${stale.map((f) => f[2]).join(" and ")} out of date: run \`npm run genui:export\`.`);
    process.exit(1);
  }
  console.log("catalog.json and SKILL.md are up to date");
} else {
  for (const [path, content] of files) {
    mkdirSync(dirname(path), { recursive: true });
    writeFileSync(path, content);
    console.log(`wrote ${path} (${content.length} chars)`);
  }
}
