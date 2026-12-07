/**
 * True when `file` matches an `accept` string such as "image/png,.pdf,text/*".
 * Mirrors how AssistantUI's CompositeAttachmentAdapter routes files: extensions by name,
 * exact MIME types, and "type/*" wildcards. Browsers leave `file.type` empty for .md files,
 * so the extension is checked too.
 */
export function isAcceptedFile(file, accept) {
  if (!file) return false;
  const rules = String(accept ?? "")
    .split(",")
    .map((rule) => rule.trim().toLowerCase())
    .filter(Boolean);
  if (rules.includes("*")) return true;

  const name = String(file.name ?? "").toLowerCase();
  const extension = name.includes(".") ? `.${name.split(".").pop()}` : "";
  const mime = String(file.type ?? "").split(";", 1)[0].trim().toLowerCase();

  return rules.some((rule) => {
    if (rule.startsWith(".")) return rule === extension;
    if (rule.endsWith("/*")) return mime.startsWith(rule.slice(0, -1));
    return rule === mime;
  });
}
