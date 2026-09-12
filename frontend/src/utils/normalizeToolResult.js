export function normalizeToolResult(result) {
  if (!result || typeof result === "object") return result;

  if (typeof result === "string") {
    try {
      return JSON.parse(result);
    } catch {
      return { error: "Tool returned malformed data.", raw: result };
    }
  }

  return result;
}
