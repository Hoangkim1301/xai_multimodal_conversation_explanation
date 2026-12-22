import { useState } from "react";
import { checkLlmSetup, saveLlmSetup } from "../../services/setupApi";
import { setSelectedLlm } from "../../lib/selectedLlm";
import {
  PROVIDER_OPTIONS,
  defaultModelChoice,
  emptySetupValues,
  providerOption,
  trimSetupValues,
  validateSetupValues,
} from "../../utils/llmSetup";

const INPUT_CLASS =
  "w-full rounded-sm border border-input bg-background px-2 py-1.5 text-sm text-foreground focus:outline-hidden focus:ring-1 focus:ring-blue-400";
const LABEL_CLASS = "mb-1 block text-xs font-medium text-muted-foreground";
const ERROR_CLASS = "mt-1 text-xs text-red-600 dark:text-red-400";

function initialValues(status) {
  if (!status?.configured) {
    return emptySetupValues();
  }
  return {
    provider: status.provider ?? "openai-compatible",
    baseUrl: status.base_url ?? "",
    apiKey: "",
    model: status.agent_model ?? "",
  };
}

/**
 * Form for the LLM connection. Used full-page on first run (`variant="page"`) and in a dialog
 * when the user changes it later (`variant="modal"`).
 */
export default function LlmSetupForm({ status, onSaved, onCancel, variant = "page" }) {
  const [values, setValues] = useState(() => initialValues(status));
  const [fieldErrors, setFieldErrors] = useState({});
  const [submitError, setSubmitError] = useState("");
  const [unreachable, setUnreachable] = useState(null);
  const [warning, setWarning] = useState("");
  const [saving, setSaving] = useState(false);
  const [savedResult, setSavedResult] = useState(null);
  // null until the connection has been checked; the model field shows after that.
  const [models, setModels] = useState(null);

  // The server reuses the saved key only for the saved address.
  const keyAlreadySaved = Boolean(
    status?.api_key_set && values.baseUrl.trim().replace(/\/+$/, "") === status.base_url
  );
  const option = providerOption(values.provider);

  function update(field, value) {
    setValues((current) => ({ ...current, [field]: value }));
    setFieldErrors((current) => ({ ...current, [field]: undefined }));
    if (field !== "model") {
      setModels(null);
      setSubmitError("");
      setUnreachable(null);
    }
  }

  async function connect() {
    const errors = validateSetupValues(values);
    setFieldErrors(errors);
    if (Object.keys(errors).length > 0) {
      return;
    }

    setSaving(true);
    setSubmitError("");
    setUnreachable(null);
    try {
      const check = await checkLlmSetup(trimSetupValues(values));
      const names = check.models ?? [];
      if (!check.reachable) {
        setSubmitError(check.message);
        setUnreachable(check);
      }
      setModels(names);
      setValues((current) => ({
        ...current,
        model: defaultModelChoice(names, current.model),
      }));
    } catch (error) {
      setSubmitError(error.message);
    } finally {
      setSaving(false);
    }
  }

  async function submit(skipCheck) {
    const errors = validateSetupValues(values, { requireModel: true });
    setFieldErrors(errors);
    if (Object.keys(errors).length > 0) {
      return;
    }

    setSaving(true);
    setSubmitError("");
    setUnreachable(null);
    setWarning("");
    try {
      const result = await saveLlmSetup({
        ...trimSetupValues(values),
        skip_check: skipCheck,
      });
      // A model picked earlier in the composer would hide the new default.
      setSelectedLlm(null);
      if ((skipCheck && !result.check?.reachable)) {
        setWarning(result.check?.message ?? "Saved.");
        setSavedResult(result);
      } else {
        onSaved?.(result);
      }
    } catch (error) {
      setSubmitError(error.message);
      if (error.check && !error.check.reachable) {
        setUnreachable(error.check);
      }
    } finally {
      setSaving(false);
    }
  }

  function handleSubmit(event) {
    event.preventDefault();
    if (models === null || unreachable) {
      connect();
    } else {
      submit(false);
    }
  }

  const wrapperClass =
    variant === "page"
      ? "flex min-h-screen items-center justify-center bg-muted p-4"
      : "";
  const cardClass =
    variant === "page"
      ? "w-full max-w-lg rounded-xl border border-gray-200 bg-card p-6 shadow-xs dark:border-gray-800"
      : "space-y-4";

  return (
    <div className={wrapperClass}>
      <div className={cardClass}>
        {variant === "page" && (
          <div className="mb-5 space-y-1">
            <h1 className="text-lg font-bold text-foreground">
              Connect a language model
            </h1>
            <p className="text-sm text-muted-foreground">
              Choose the server that runs the chat model. These settings are saved in the
              container&apos;s data volume, so you only enter them once.
            </p>
          </div>
        )}

        <form onSubmit={handleSubmit} className="space-y-4" noValidate>
          <div>
            <label htmlFor="llm-provider" className={LABEL_CLASS}>
              Server type
            </label>
            <select
              id="llm-provider"
              value={values.provider}
              onChange={(event) => update("provider", event.target.value)}
              className={INPUT_CLASS}
              disabled={saving}
            >
              {PROVIDER_OPTIONS.map((item) => (
                <option key={item.value} value={item.value}>
                  {item.label}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label htmlFor="llm-base-url" className={LABEL_CLASS}>
              Server address
            </label>
            <input
              id="llm-base-url"
              type="text"
              value={values.baseUrl}
              placeholder={option.baseUrlPlaceholder}
              onChange={(event) => update("baseUrl", event.target.value)}
              className={INPUT_CLASS}
              disabled={saving}
              autoComplete="off"
            />
            {fieldErrors.baseUrl && <p className={ERROR_CLASS}>{fieldErrors.baseUrl}</p>}
            <p className="mt-1 text-xs text-muted-foreground">
              vLLM must listen on all interfaces (<code>--host 0.0.0.0</code>). Leave the API key
              empty unless the server was started with <code>--api-key</code>.
            </p>
          </div>

          <div>
            <label htmlFor="llm-api-key" className={LABEL_CLASS}>
              API key{" "}
              <span className="font-normal text-gray-400">(optional)</span>
            </label>
            <input
              id="llm-api-key"
              type="password"
              value={values.apiKey}
              placeholder={
                keyAlreadySaved ? "Saved key is kept. Type a new one to replace it." : ""
              }
              onChange={(event) => update("apiKey", event.target.value)}
              className={INPUT_CLASS}
              disabled={saving}
              autoComplete="new-password"
            />
            {fieldErrors.apiKey && <p className={ERROR_CLASS}>{fieldErrors.apiKey}</p>}
          </div>

          {models !== null && (
            <div>
              <label htmlFor="llm-model" className={LABEL_CLASS}>
                Model
              </label>
              {models.length > 0 ? (
                <select
                  id="llm-model"
                  value={values.model}
                  onChange={(event) => update("model", event.target.value)}
                  className={INPUT_CLASS}
                  disabled={saving}
                >
                  <option value="" disabled>
                    Choose a model
                  </option>
                  {models.map((name) => (
                    <option key={name} value={name}>
                      {name}
                    </option>
                  ))}
                </select>
              ) : (
                <input
                  id="llm-model"
                  type="text"
                  value={values.model}
                  placeholder="Model name as the server serves it"
                  onChange={(event) => update("model", event.target.value)}
                  className={INPUT_CLASS}
                  disabled={saving}
                  autoComplete="off"
                />
              )}
              {fieldErrors.model && <p className={ERROR_CLASS}>{fieldErrors.model}</p>}
              <p className="mt-1 text-xs text-muted-foreground">
                Used by default. It needs tool calling. You can switch models in the chat.
              </p>
            </div>
          )}

          {submitError && (
            <p
              role="alert"
              className="rounded-sm bg-red-50 px-3 py-2 text-xs text-red-700 dark:bg-red-950/40 dark:text-red-300"
            >
              {submitError}
            </p>
          )}

          {unreachable && (
            <div className="space-y-2 rounded-sm bg-yellow-50 px-3 py-2 text-xs text-yellow-800 dark:bg-yellow-950/40 dark:text-yellow-200">
              <p>
                You can save these settings anyway, for example if the server starts later. The
                chat will fail until it can be reached.
              </p>
              <button
                type="button"
                onClick={() => submit(true)}
                disabled={saving}
                className="rounded-sm bg-yellow-600 px-3 py-1.5 font-medium text-white hover:bg-yellow-700 disabled:opacity-50"
              >
                Save anyway
              </button>
            </div>
          )}

          {warning && (
            <div className="space-y-2 rounded-sm bg-yellow-50 px-3 py-2 text-xs text-yellow-800 dark:bg-yellow-950/40 dark:text-yellow-200">
              <p>{warning}</p>
              <button
                type="button"
                onClick={() => (onSaved ? onSaved(savedResult) : null)}
                className="rounded-sm bg-yellow-600 px-3 py-1.5 font-medium text-white hover:bg-yellow-700"
              >
                Continue
              </button>
            </div>
          )}

          <div className="flex items-center justify-end gap-2 pt-1">
            {onCancel && (
              <button
                type="button"
                onClick={onCancel}
                disabled={saving}
                className="rounded-lg bg-muted px-4 py-2 text-sm font-medium text-muted-foreground hover:bg-border disabled:opacity-50"
              >
                Cancel
              </button>
            )}
            <button
              type="submit"
              disabled={saving}
              className="rounded-lg bg-blue-600 px-4 py-2 text-sm font-medium text-white hover:bg-blue-700 disabled:opacity-50"
            >
              {saving ? "Checking connection..." : models === null ? "Connect" : unreachable ? "Try again" : "Save"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
