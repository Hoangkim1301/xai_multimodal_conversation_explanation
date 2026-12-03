const ALLOWED_IMAGE_ACCEPT = "image/png,image/jpeg,image/bmp,image/webp";

function generateAttachmentId() {
  if (typeof globalThis.crypto?.randomUUID === "function") {
    return globalThis.crypto.randomUUID();
  }
  return `att-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

function defaultCreateObjectUrl(file) {
  return URL.createObjectURL(file);
}

function defaultRevokeObjectUrl(url) {
  URL.revokeObjectURL(url);
}

/**
 * Client-side AttachmentAdapter for staging one image in the composer and
 * placing an optimistic `blob:` URL into chat history when sent.
 */
export function createImageAttachmentAdapter(
  pendingFilesMap,
  {
    createObjectUrl = defaultCreateObjectUrl,
    revokeObjectUrl = defaultRevokeObjectUrl,
  } = {},
) {
  const staged = new Map();

  return {
    accept: ALLOWED_IMAGE_ACCEPT,

    async add({ file }) {
      if (!file || typeof file.type !== "string" || !file.type.startsWith("image/")) {
        throw new Error("Choose an image file (PNG, JPG, BMP, or WebP).");
      }
      const id = generateAttachmentId();
      const blobUrl = createObjectUrl(file);
      staged.set(id, { file, blobUrl });
      return {
        id,
        type: "image",
        name: file.name,
        contentType: file.type,
        file,
        status: { type: "requires-send" },
      };
    },

    async remove(attachment) {
      const entry = staged.get(attachment.id);
      if (entry) {
        staged.delete(attachment.id);
        if (!pendingFilesMap.has(entry.blobUrl)) {
          revokeObjectUrl(entry.blobUrl);
        }
      }
    },

    async send(attachment) {
      const entry = staged.get(attachment.id);
      const file = entry?.file ?? attachment.file;
      const blobUrl = entry?.blobUrl ?? (file ? createObjectUrl(file) : null);
      if (entry) {
        staged.delete(attachment.id);
      }
      if (!file || !blobUrl) {
        throw new Error("Could not prepare the image attachment for sending.");
      }
      pendingFilesMap.set(blobUrl, file);
      return {
        ...attachment,
        status: { type: "complete" },
        content: [{ type: "image", image: blobUrl }],
      };
    },
  };
}

function extractImageUrl(part) {
  if (!part || typeof part !== "object" || part.type !== "image_url") {
    return null;
  }
  if (typeof part.image_url === "string") {
    return part.image_url;
  }
  if (part.image_url && typeof part.image_url.url === "string") {
    return part.image_url.url;
  }
  return null;
}

function hasPendingUploads(messages, pendingFilesMap) {
  if (!pendingFilesMap || pendingFilesMap.size === 0 || !Array.isArray(messages)) {
    return false;
  }
  return messages.some((message) => {
    if (message?.type !== "human" || !Array.isArray(message.content)) {
      return false;
    }
    return message.content.some((part) => {
      const url = extractImageUrl(part);
      return url !== null && pendingFilesMap.has(url);
    });
  });
}

/**
 * Uploads any pending `blob:` images inside outgoing human messages before
 * streaming to LangGraph and rewrites their URLs to durable thread endpoints.
 */
export async function resolvePendingImageUploads(
  messages,
  pendingFilesMap,
  initialize,
  uploadFn,
  contentUrlFn,
) {
  if (!hasPendingUploads(messages, pendingFilesMap)) {
    return messages;
  }

  const initResult = await initialize();
  const threadId = initResult?.externalId ?? initResult?.remoteId;
  if (!threadId) {
    throw new Error("Could not determine the chat thread ID for image upload.");
  }

  const uploadedUrls = new Map();
  const resolvedMessages = [];

  for (const message of messages) {
    if (message?.type !== "human" || !Array.isArray(message.content)) {
      resolvedMessages.push(message);
      continue;
    }

    let changed = false;
    const nextContent = [];
    for (const part of message.content) {
      const url = extractImageUrl(part);
      if (url === null || !pendingFilesMap.has(url)) {
        nextContent.push(part);
        continue;
      }

      let serverUrl = uploadedUrls.get(url);
      if (!serverUrl) {
        const file = pendingFilesMap.get(url);
        const uploaded = await uploadFn(file, threadId, { preservePrevious: true });
        serverUrl = contentUrlFn(threadId, uploaded.instance_id);
        uploadedUrls.set(url, serverUrl);
        pendingFilesMap.delete(url);
      }

      changed = true;
      if (typeof part.image_url === "string") {
        nextContent.push({ ...part, image_url: serverUrl });
      } else {
        nextContent.push({ ...part, image_url: { ...part.image_url, url: serverUrl } });
      }
    }

    resolvedMessages.push(changed ? { ...message, content: nextContent } : message);
  }

  return resolvedMessages;
}
