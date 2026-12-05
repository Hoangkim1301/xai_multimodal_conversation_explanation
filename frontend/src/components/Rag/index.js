/**
 * Entry point of the document-RAG UI. App.jsx imports it with `import()` only after
 * `checkRagAvailable()` succeeds, so with RAG off this chunk is never fetched or evaluated.
 */
export { default as SearchDocumentsToolUI } from "./SearchDocumentsToolUI.jsx";
export { default as RagLibraryPanel } from "./RagLibraryPanel.jsx";
export { default as DocumentDraftChip } from "./DocumentDraftChip.jsx";
export { createDocumentAttachmentAdapter, DOCUMENT_ACCEPT } from "./documentAttachmentAdapter.js";
