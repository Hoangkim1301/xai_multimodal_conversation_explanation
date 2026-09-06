export function normalizeToolResult(result) {
  if (!result || typeof result === "object") return result;

  if (typeof result === "string") {
    try {
      return JSON.parse(result);
    } catch {
      return { raw: result };
    }
  }

  return result;
}
