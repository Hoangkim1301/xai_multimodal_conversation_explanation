import test from "node:test";
import assert from "node:assert/strict";
import {
  PROVIDER_OPTIONS,
  emptySetupValues,
  providerOption,
  trimSetupValues,
  validateSetupValues,
} from "../../src/utils/llmSetup.js";

const complete = {
  provider: "ollama",
  baseUrl: "https://ollama.com",
  agentModel: "llama3.1",
  apiKey: "",
};

test("a complete Ollama form has no errors", () => {
  assert.deepEqual(validateSetupValues(complete), {});
});

test("requires a server address with an http scheme and a host", () => {
  assert.ok(validateSetupValues({ ...complete, baseUrl: "" }).baseUrl);
  assert.ok(validateSetupValues({ ...complete, baseUrl: "ollama.com" }).baseUrl);
  assert.ok(validateSetupValues({ ...complete, baseUrl: "http://" }).baseUrl);
  assert.equal(validateSetupValues({ ...complete, baseUrl: "http://host:11434" }).baseUrl, undefined);
});

test("requires a model name", () => {
  assert.ok(validateSetupValues({ ...complete, agentModel: "   " }).agentModel);
});

test("OpenAI-compatible does not require a key", () => {
  const values = {
    provider: "openai-compatible",
    baseUrl: "http://gpu:8000/v1",
    agentModel: "served",
    apiKey: "",
  };
  assert.deepEqual(validateSetupValues(values), {});
});

test("Ollama does not require a key", () => {
  assert.equal(validateSetupValues({ ...complete, apiKey: "" }).apiKey, undefined);
});

test("example placeholders are kept, but no field is prefilled with a value", () => {
  for (const option of PROVIDER_OPTIONS) {
    assert.equal(typeof option.baseUrlPlaceholder, "string");
    assert.equal("keyRequired" in option, false);
  }
  assert.equal(emptySetupValues().baseUrl, "");
  assert.equal(emptySetupValues().agentModel, "");
  assert.equal(providerOption("ollama").value, "ollama");
});

test("trimSetupValues produces the API payload and drops a blank key to null", () => {
  assert.deepEqual(
    trimSetupValues({
      provider: "ollama",
      baseUrl: "  http://host:11434  ",
      agentModel: " llama3.1 ",
      apiKey: "   ",
    }),
    {
      provider: "ollama",
      base_url: "http://host:11434",
      agent_model: "llama3.1",
      api_key: null,
    },
  );
});

test("empty defaults start on Ollama with blank fields", () => {
  assert.deepEqual(emptySetupValues(), {
    provider: "ollama",
    baseUrl: "",
    agentModel: "",
    apiKey: "",
  });
});
