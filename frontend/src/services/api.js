const API_BASE = "/api";

function normalizeHistory(history) {
  return history.map(({ role, content }) => ({ role, content }));
}

function parseServerSentEvent(block) {
  const event = { type: "message", data: null };
  const dataLines = [];

  for (const line of block.split("\n")) {
    if (line.startsWith("event:")) {
      event.type = line.slice(6).trim();
      continue;
    }

    if (line.startsWith("data:")) {
      dataLines.push(line.slice(5).trimStart());
    }
  }

  const dataText = dataLines.join("\n");
  if (dataText) {
    event.data = JSON.parse(dataText);
  }

  return event;
}

export async function sendMessage(message, history) {
  const response = await fetch(`${API_BASE}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, history: normalizeHistory(history) }),
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(error.detail || `Request failed: ${response.status}`);
  }

  return response.json();
}

export async function streamMessage(message, history, { onChunk } = {}) {
  const response = await fetch(`${API_BASE}/chat/stream`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    },
    body: JSON.stringify({ message, history: normalizeHistory(history) }),
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(error.detail || `Request failed: ${response.status}`);
  }

  if (!response.body) {
    throw new Error("Streaming is not supported by this browser");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finalPayload = null;

  const processBuffer = (flush = false) => {
    if (flush) {
      buffer += decoder.decode();
    }

    const events = buffer.split("\n\n");
    buffer = events.pop() ?? "";

    for (const rawEvent of events) {
      if (!rawEvent.trim()) {
        continue;
      }

      const { type, data } = parseServerSentEvent(rawEvent);

      if (type === "chunk") {
        if (typeof data?.delta === "string" && data.delta.length > 0) {
          onChunk?.(data.delta);
        }
        continue;
      }

      if (type === "done") {
        finalPayload = data;
        continue;
      }

      if (type === "error") {
        throw new Error(data?.detail || "Streaming request failed");
      }
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) {
      processBuffer(true);
      break;
    }

    buffer += decoder.decode(value, { stream: true });
    processBuffer();
  }

  if (!finalPayload) {
    throw new Error("Streaming response ended before completion");
  }

  return finalPayload;
}

export async function checkHealth() {
  const response = await fetch(`${API_BASE}/health`);
  return response.json();
}

// ---------------------------------------------------------------------------
// Model upload
// ---------------------------------------------------------------------------

export async function uploadModel(file, metadata) {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("metadata", JSON.stringify(metadata));

  const response = await fetch(`${API_BASE}/upload`, {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(error.detail ?? `Upload failed: ${response.status}`);
  }

  return response.json();
}

// ---------------------------------------------------------------------------
// Model registry
// ---------------------------------------------------------------------------

export async function listModels() {
  const response = await fetch(`${API_BASE}/models`);
  if (!response.ok) {
    throw new Error(`Failed to list models: ${response.status}`);
  }
  return response.json();
}

export async function activateModel(modelId) {
  const response = await fetch(`${API_BASE}/models/${encodeURIComponent(modelId)}/activate`, {
    method: "POST",
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(error.detail ?? `Activate failed: ${response.status}`);
  }
  return response.json();
}

export async function deleteModel(modelId) {
  const response = await fetch(`${API_BASE}/models/${encodeURIComponent(modelId)}`, {
    method: "DELETE",
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(error.detail ?? `Delete failed: ${response.status}`);
  }
  return response.json();
}

export async function renameModel(modelId, name) {
  const response = await fetch(`${API_BASE}/models/${encodeURIComponent(modelId)}/rename`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name }),
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(error.detail ?? `Rename failed: ${response.status}`);
  }
  return response.json();
}
