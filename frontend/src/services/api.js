const API_BASE = "/api";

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

export async function inspectModel(file) {
  const formData = new FormData();
  formData.append("file", file);

  const response = await fetch(`${API_BASE}/upload/inspect`, {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(error.detail ?? `Inspection failed: ${response.status}`);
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

export async function listModelKnowledge(modelId) {
  const response = await fetch(
    `${API_BASE}/models/${encodeURIComponent(modelId)}/knowledge`,
  );
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(error.detail ?? `Failed to list model documents: ${response.status}`);
  }
  return response.json();
}

export async function uploadModelKnowledge(modelId, file) {
  const formData = new FormData();
  formData.append("file", file);

  const response = await fetch(
    `${API_BASE}/models/${encodeURIComponent(modelId)}/knowledge`,
    { method: "POST", body: formData },
  );
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(error.detail ?? `Document upload failed: ${response.status}`);
  }
  return response.json();
}

export async function deleteModelKnowledge(modelId, filename) {
  const response = await fetch(
    `${API_BASE}/models/${encodeURIComponent(modelId)}/knowledge/${encodeURIComponent(filename)}`,
    { method: "DELETE" },
  );
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(error.detail ?? `Document delete failed: ${response.status}`);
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

// ---------------------------------------------------------------------------
// Training-data upload
// ---------------------------------------------------------------------------

export async function uploadTrainingData(modelId, file) {
  const formData = new FormData();
  formData.append("model_id", modelId);
  formData.append("file", file);

  const response = await fetch(`${API_BASE}/upload/training-data`, {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(error.detail ?? `Training-data upload failed: ${response.status}`);
  }

  return response.json();
}

// ---------------------------------------------------------------------------
// Per-chat instance upload
// ---------------------------------------------------------------------------

export async function uploadInstance(file, threadId) {
  const formData = new FormData();
  formData.append("file", file);
  if (threadId) formData.append("thread_id", threadId);

  const response = await fetch(`${API_BASE}/upload/instance`, {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(error.detail ?? "Instance upload failed");
  }

  return response.json();
}

export async function getThreadInstance(threadId) {
  const response = await fetch(`${API_BASE}/threads/${encodeURIComponent(threadId)}/instance`);
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(error.detail ?? "Could not load the chat image");
  }
  return response.json();
}

export async function deleteThreadInstance(threadId) {
  const response = await fetch(`${API_BASE}/threads/${encodeURIComponent(threadId)}/instance`, {
    method: "DELETE",
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(error.detail ?? "Could not remove the chat image");
  }
  return response.json();
}

export function threadInstanceContentUrl(threadId) {
  return `${API_BASE}/threads/${encodeURIComponent(threadId)}/instance/content`;
}
