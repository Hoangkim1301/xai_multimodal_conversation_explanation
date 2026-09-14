export function isInternalAgentMessage(chunk) {
  if (!chunk || typeof chunk.event !== "string") return false;
  if (!chunk.event.startsWith("messages")) return false;

  const metadata = Array.isArray(chunk.data) ? chunk.data[1] : null;
  const node = metadata?.langgraph_node;
  const tags = metadata?.tags;
  return (
    node === "route_model" ||
    node?.startsWith?.("route_model:") ||
    (Array.isArray(tags) && tags.includes("nostream"))
  );
}
