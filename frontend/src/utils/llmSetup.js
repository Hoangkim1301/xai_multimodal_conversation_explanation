// Pure helpers for the LLM setup form. Kept free of React so they can be unit-tested.

export const PROVIDER_OPTIONS = [
  {
    value: "ollama",
    label: "Ollama (Ollama Cloud, or Ollama running on this computer)",
    baseUrlPlaceholder: "https://ollama.com",
    keyRequired: false,
  },
  {
    value: "openai-compatible",
    label: "OpenAI-compatible (vLLM, LM Studio, or a university server)",
    baseUrlPlaceholder: "http://SERVER-ADDRESS:8000/v1",
    keyRequired: true,
  },
];

export function emptySetupValues() {
  return {
    provider: "ollama",
    baseUrl: "",
    agentModel: "",
    apiKey: "",
  };
}

export function providerOption(provider) {
  return PROVIDER_OPTIONS.find((option) => option.value === provider) ?? PROVIDER_OPTIONS[0];
}

/**
 * Returns a map of field name to message. An empty object means the form can be submitted.
 * `keyAlreadySaved` lets a blank key pass when the backend already holds one for this provider.
 */
export function validateSetupValues(values, { keyAlreadySaved = false } = {}) {
  const errors = {};
  const baseUrl = (values.baseUrl ?? "").trim();
  const agentModel = (values.agentModel ?? "").trim();
  const apiKey = (values.apiKey ?? "").trim();

  if (!baseUrl) {
    errors.baseUrl = "Enter the server address.";
  } else if (!/^https?:\/\/[^/\s]+/i.test(baseUrl)) {
    errors.baseUrl = "The address must start with http:// or https:// and include a host.";
  }

  if (!agentModel) {
    errors.agentModel = "Enter the exact model name the server uses.";
  }

  const option = providerOption(values.provider);
  if (option.keyRequired && !apiKey && !keyAlreadySaved) {
    errors.apiKey = "This provider needs an API key.";
  }

  return errors;
}

export function trimSetupValues(values) {
  return {
    provider: values.provider,
    base_url: (values.baseUrl ?? "").trim(),
    agent_model: (values.agentModel ?? "").trim(),
    api_key: (values.apiKey ?? "").trim() || null,
  };
}
