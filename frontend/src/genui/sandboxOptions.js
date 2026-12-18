// Isolation settings for every frame that renders model-written HTML (docs/adr/0010).
//
// One place on purpose: the widget tool and the artifact panel both render through
// SandboxFrame, so this is the single setup to review. Pure module, so a test can pin it.

// No network, no CDN, no eval: a widget is self-contained HTML, CSS and JS.
export const SANDBOX_CSP = Object.freeze({
  cdnOrigins: [],
  connectOrigins: [],
  imageOrigins: [],
  frameOrigins: [],
  fontStyleOrigins: [],
  fontOrigins: [],
  allowEval: false,
});

// Handler names the host never passes to a frame. A widget must not call tools of the app, write
// into later prompts, or write the clipboard on its own (docs/adr/0010).
export const FORBIDDEN_HANDLERS = Object.freeze([
  "onCallTool",
  "onUpdateModelContext",
  "onCopyText",
  "onMessage",
]);

export function isHttpUrl(value) {
  try {
    const { protocol } = new URL(String(value));
    return protocol === "http:" || protocol === "https:";
  } catch {
    return false;
  }
}

// `ask(message)` shows a confirmation in host UI and returns true to go ahead.
export function createSandboxOptions({ ask, setPrompt }) {
  return {
    // A `null` origin in a sandbox="allow-scripts" iframe: nothing is loaded from a shim domain
    // (the deployment is private and may be offline). Cost: no storage, weaker process isolation.
    opaqueOrigin: true,
    csp: SANDBOX_CSP,
    // Links open only after the user agrees, because a URL can carry what the widget knows.
    onOpenLink: (url) => {
      if (!isHttpUrl(url)) return;
      if (ask(`This widget wants to open ${url}. Open it in a new tab?`)) {
        window.open(url, "_blank", "noopener,noreferrer");
      }
    },
    // A prompt from a widget goes to the composer for the user to read, never into a run.
    onPrompt: (text) => setPrompt(String(text ?? "")),
  };
}
