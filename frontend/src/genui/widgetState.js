// What a widget tool call shows (docs/adr/0010, phase 3). Pure, so a test can pin it.

// The widget artifact of a finished call, or null: `ToolMessage.artifact` of `build_widget` and
// `edit_widget` is `{title, version, html, source_call_ids}`.
export function widgetForPart({ artifact }) {
  if (!artifact || typeof artifact !== "object" || typeof artifact.html !== "string") return null;
  if (!artifact.html.trim()) return null;
  return {
    title: String(artifact.title ?? "Widget"),
    version: Number(artifact.version) || 1,
    html: artifact.html,
  };
}

// The tools return "ERROR: ..." text and no artifact when they refuse.
export function isWidgetError(result) {
  return typeof result === "string" && result.startsWith("ERROR");
}
