import assert from "node:assert/strict";
import test from "node:test";
import { buildCsp } from "generative-frame";
import {
  createSandboxOptions,
  FORBIDDEN_HANDLERS,
  isHttpUrl,
  SANDBOX_CSP,
} from "../../src/genui/sandboxOptions.js";

const options = createSandboxOptions({ ask: () => true, setPrompt: () => {} });

test("frames use an opaque origin so no third-party shim domain is loaded", () => {
  assert.equal(options.opaqueOrigin, true);
  assert.equal("unsafeShimDomain" in options, false);
  assert.equal("frame" in options, false);
  assert.equal("id" in options, false);
});

test("the policy closes the network, CDNs, nested frames and eval", () => {
  const policy = buildCsp(SANDBOX_CSP);
  assert.match(policy, /default-src 'none'/);
  assert.match(policy, /connect-src 'none'/);
  assert.match(policy, /frame-src 'none'/);
  assert.doesNotMatch(policy, /unsafe-eval/);
  for (const origin of ["cdnjs.cloudflare.com", "cdn.jsdelivr.net", "unpkg.com", "esm.sh"]) {
    assert.doesNotMatch(policy, new RegExp(origin.replace(".", "\\.")));
  }
});

test("the host passes none of the handlers that give a widget reach", () => {
  for (const name of FORBIDDEN_HANDLERS) {
    assert.equal(name in options, false, `${name} must not be passed`);
  }
});

test("a prompt from a widget goes to the composer and is never sent", () => {
  const seen = [];
  const handlers = createSandboxOptions({ ask: () => true, setPrompt: (t) => seen.push(t) });
  handlers.onPrompt("what if the age is 40?");
  assert.deepEqual(seen, ["what if the age is 40?"]);
});

test("a link opens only after confirmation and only for http and https", () => {
  const opened = [];
  globalThis.window = { open: (...args) => opened.push(args) };
  try {
    const asked = [];
    const yes = createSandboxOptions({ ask: (m) => (asked.push(m), true), setPrompt: () => {} });
    yes.onOpenLink("https://example.org/a?x=1");
    yes.onOpenLink("javascript:alert(1)");
    yes.onOpenLink("not a url");
    assert.equal(asked.length, 1);
    assert.deepEqual(opened, [["https://example.org/a?x=1", "_blank", "noopener,noreferrer"]]);

    const no = createSandboxOptions({ ask: () => false, setPrompt: () => {} });
    no.onOpenLink("https://example.org/b");
    assert.equal(opened.length, 1);
  } finally {
    delete globalThis.window;
  }
});

test("isHttpUrl rejects other schemes", () => {
  assert.equal(isHttpUrl("http://a.b"), true);
  assert.equal(isHttpUrl("data:text/html,<b>x</b>"), false);
  assert.equal(isHttpUrl("file:///etc/passwd"), false);
});
