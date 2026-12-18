import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { validateSpec } from "generative-frame/spec";
import { buildGenuiCatalog } from "../../src/genui/catalog.js";
import { findToolPart, isSpecError, specForPart } from "../../src/genui/specState.js";

const PATCHES = [
  '{"op":"add","path":"/root","value":"c"}',
  '{"op":"add","path":"/elements/c","value":{"type":"Card","props":{"title":"Hi"}}}',
].join("\n");

test("the artifact of the result is what a finished call shows", () => {
  const artifact = { spec: { root: "c", elements: {}, state: {} }, issues: [{ code: "x" }] };
  const shown = specForPart({ args: { patches: PATCHES }, artifact, running: false });
  assert.equal(shown.spec, artifact.spec);
  assert.equal(shown.streaming, false);
  assert.equal(shown.issues.length, 1);
});

test("while the call streams the spec is rebuilt from the growing patches", () => {
  const half = `${PATCHES.split("\n")[0]}\n{"op":"add","path":"/elements/c","val`;
  // The root is known after the first line; the half-written element is not drawn yet.
  const early = specForPart({ args: { patches: half }, running: true });
  assert.deepEqual(early.spec.elements, {});
  assert.equal(specForPart({ args: { patches: "" }, running: true }), null);
  const shown = specForPart({ args: { patches: PATCHES }, running: true });
  assert.equal(shown.spec.root, "c");
  assert.equal(shown.streaming, true);
});

test("patches that continue an earlier spec wait for the artifact", () => {
  const patch = '{"op":"replace","path":"/elements/c/props/title","value":"B"}';
  assert.equal(specForPart({ args: { patches: patch }, running: true }), null);
});

test("a complete spec argument renders at once", () => {
  const spec = { root: "a", elements: { a: { type: "Divider", props: {} } }, state: {} };
  assert.equal(specForPart({ args: { spec }, running: true }).spec, spec);
  assert.equal(specForPart({ args: {}, running: true }), null);
});

test("findToolPart searches every message of the thread", () => {
  const messages = [
    { content: [{ type: "text", text: "x" }] },
    { content: [{ type: "tool-call", toolCallId: "call_1", toolName: "get_prediction" }] },
    { content: [{ type: "tool-call", toolCallId: "call_2", toolName: "render_spec" }] },
  ];
  assert.equal(findToolPart(messages, "call_1").toolName, "get_prediction");
  assert.equal(findToolPart(messages, "nope"), null);
  assert.equal(findToolPart(undefined, "call_1"), null);
});

test("isSpecError tells an error string from a normal result", () => {
  assert.equal(isSpecError("ERROR: pass patches"), true);
  assert.equal(isSpecError('Rendered "t" (version 1).'), false);
  assert.equal(isSpecError(undefined), false);
});

test("the catalog has the default vocabulary and ToolResult, and no host actions", () => {
  const { catalog, components } = buildGenuiCatalog();
  assert.equal(Object.keys(catalog.components).length, 36);
  assert.ok("ToolResult" in components);
  assert.deepEqual(catalog.actions, {});
  const spec = {
    root: "t",
    elements: { t: { type: "ToolResult", props: { call_id: "call_1" } } },
    state: {},
  };
  assert.equal(validateSpec(spec, catalog).ok, true);
});

test("the committed backend catalog matches the frontend catalog", () => {
  const path = fileURLToPath(new URL("../../../backend/src/agent/tools/genui/catalog.json", import.meta.url));
  const exported = JSON.parse(readFileSync(path, "utf8"));
  const { catalog } = buildGenuiCatalog();
  assert.deepEqual(Object.keys(exported.components), Object.keys(catalog.components));
  for (const [name, entry] of Object.entries(exported.components)) {
    assert.deepEqual(entry.props, catalog.propsSchema(name), `props of ${name} changed`);
  }
});
