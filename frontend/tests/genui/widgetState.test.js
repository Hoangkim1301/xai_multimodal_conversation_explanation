import assert from "node:assert/strict";
import test from "node:test";
import { isWidgetError, widgetForPart } from "../../src/genui/widgetState.js";

test("a finished call shows its artifact", () => {
  const shown = widgetForPart({ artifact: { title: "Counter", version: 3, html: "<p>x</p>" } });
  assert.deepEqual(shown, { title: "Counter", version: 3, html: "<p>x</p>" });
});

test("a missing, empty or malformed artifact shows nothing", () => {
  assert.equal(widgetForPart({}), null);
  assert.equal(widgetForPart({ artifact: "x" }), null);
  assert.equal(widgetForPart({ artifact: { html: "  " } }), null);
  assert.equal(widgetForPart({ artifact: { html: 5 } }), null);
});

test("defaults fill a missing title and version", () => {
  const shown = widgetForPart({ artifact: { html: "<p/>" } });
  assert.equal(shown.title, "Widget");
  assert.equal(shown.version, 1);
});

test("an error result is recognised", () => {
  assert.equal(isWidgetError("ERROR: no widget titled x"), true);
  assert.equal(isWidgetError('Rendered widget "x"'), false);
  assert.equal(isWidgetError(undefined), false);
});
