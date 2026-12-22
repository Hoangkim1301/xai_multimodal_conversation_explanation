// Pure helpers for the LLM setup form. Kept free of React so they can be unit-tested.

export const PROVIDER_OPTIONS = [
  {
    value: "openai-compatible",
    label: "OpenAI-compatible (vLLM, LM Studio, or a university server)",
    baseUrlPlaceholder: "http://SERVER-ADDRESS:8000/v1",
  },
];

export function emptySetupValues() {
  return {
    provider: "openai-compatible",
    baseUrl: "",
    apiKey: "",
    model: "",
  };
}

/**
 * The model to preselect from the server's list: the one already in use if the server still has
 * it, else the only one there is, else none so the user has to choose.
 */
export function defaultModelChoice(models, current) {
  if (models.length === 0) return current ?? "";
  if (current && models.includes(current)) return current;
  return models.length === 1 ? models[0] : "";
}

export function providerOption(provider) {
  return PROVIDER_OPTIONS.find((option) => option.value === provider) ?? PROVIDER_OPTIONS[0];
}

/**
 * Returns a map of field name to message. An empty object means the form can be submitted.
 * The API key is optional for every provider; the server decides whether it is needed.
 */
export function validateSetupValues(values, { requireModel = false } = {}) {
  const errors = {};
  const baseUrl = (values.baseUrl ?? "").trim();

  if (!baseUrl) {
    errors.baseUrl = "Enter the server address.";
  } else if (!/^https?:\/\/[^/\s]+/i.test(baseUrl)) {
    errors.baseUrl = "The address must start with http:// or https:// and include a host.";
  }

  if (requireModel && !(values.model ?? "").trim()) {
    errors.model = "Choose a model.";
  }

  return errors;
}

export function trimSetupValues(values) {
  return {
    provider: values.provider,
    base_url: (values.baseUrl ?? "").trim(),
    api_key: (values.apiKey ?? "").trim() || null,
    agent_model: (values.model ?? "").trim(),
  };
}
