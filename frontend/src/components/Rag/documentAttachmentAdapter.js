import { isAcceptedFile } from "../../utils/fileAccept.js";
import {
  cancelRagIndexing,
  confirmRagIndexing,
  findRagJobByAttachment,
  markRagAttachmentSent,
  RAG_FINISHED_STATUSES,
  startRagUpload,
} from "./ragJobs.js";

export const DOCUMENT_ACCEPT = ".pdf,.md,.txt";
const DOCUMENT_SCOPE = "global";

function generateAttachmentId() {
  if (typeof globalThis.crypto?.randomUUID === "function") {
    return globalThis.crypto.randomUUID();
  }
  return `doc-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

/**
 * AssistantUI AttachmentAdapter for documents (PDF, md, txt) in the composer, next to the image
 * adapter (`CompositeAttachmentAdapter` in `useXAIRuntime`).
 *
 * The file never reaches the model. `add` uploads it and fetches the estimate; the chip shows the
 * estimate and offers Index. `send` confirms the job if the user has not, and returns a complete
 * attachment with empty `content`, which the LangGraph converter turns into no message parts.
 * `remove` cancels the job while it is still unsent. The ingestion itself runs on the backend.
 */
export function createDocumentAttachmentAdapter() {
  return {
    accept: DOCUMENT_ACCEPT,

    async add({ file }) {
      if (!isAcceptedFile(file, DOCUMENT_ACCEPT)) {
        throw new Error("Choose a PDF, Markdown or text file.");
      }
      const id = generateAttachmentId();
      await startRagUpload(file, DOCUMENT_SCOPE, { attachmentId: id });
      return {
        id,
        type: "document",
        name: file.name,
        contentType: file.type,
        file,
        status: { type: "requires-action", reason: "composer-send" },
      };
    },

    async remove(attachment) {
      const record = findRagJobByAttachment(attachment.id);
      if (!record || record.sent || RAG_FINISHED_STATUSES.has(record.status)) return;
      await cancelRagIndexing(record.jobId);
    },

    async send(attachment) {
      const record = findRagJobByAttachment(attachment.id);
      if (record?.status === "awaiting_confirmation") {
        await confirmRagIndexing(record.jobId);
      }
      if (record) markRagAttachmentSent(attachment.id);
      return { ...attachment, status: { type: "complete" }, content: [] };
    },
  };
}
