import { useEffect, useState, useSyncExternalStore } from "react";
import { getLlmModels, onLlmSetupSaved } from "../../services/setupApi";
import { useSetup } from "../Setup/setupContext";
import {
  getSelectedLlm,
  setSelectedLlm,
  subscribeToSelectedLlm,
} from "../../lib/selectedLlm";
import {
  ComposerMenu,
  ComposerModelItem,
  ComposerModelTrigger,
} from "../assistant-ui/elements/composer-model";
import { ClaudeLogo, GeminiLogo, OpenAILogo } from "../assistant-ui/elements/logos";

// Server model names are free text, so the provider comes from the name's prefix (after any
// "openai/"-style path). Names that match none get no logo.
const PROVIDER_LOGOS = [
  [/^claude/i, ClaudeLogo],
  [/^(gpt|chatgpt|o\d)/i, OpenAILogo],
  [/^gemini/i, GeminiLogo],
];

function providerLogo(name) {
  const base = name.split("/").pop();
  const match = PROVIDER_LOGOS.find(([pattern]) => pattern.test(base));
  if (!match) return null;
  const Logo = match[1];
  return <Logo className="size-4 shrink-0" />;
}

/**
 * Model pill in the composer: shows the chat model and lists what the server reports at
 * `/models`. The choice is sent with each run (`llm_model`), so it can change mid-chat.
 * The list is read again every time the menu opens, so a new server address shows up at once.
 */
export default function ModelPicker() {
  const selected = useSyncExternalStore(subscribeToSelectedLlm, getSelectedLlm);
  const [{ models, default: configured }, setList] = useState({ models: [], default: null });
  const [open, setOpen] = useState(false);
  const { configured: isSetUp } = useSetup();
  const [setupVersion, setSetupVersion] = useState(0);

  useEffect(() => onLlmSetupSaved(() => setSetupVersion((value) => value + 1)), []);

  useEffect(() => {
    const controller = new AbortController();
    getLlmModels(controller.signal)
      .then(setList)
      .catch(() => {});
    return () => controller.abort();
  }, [open, setupVersion]);

  useEffect(() => {
    if (!open) return undefined;
    const onKey = (event) => event.key === "Escape" && setOpen(false);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open]);

  // A saved choice the server no longer lists would fail every run: drop it, use the default.
  useEffect(() => {
    if (selected && models.length > 0 && !models.includes(selected)) setSelectedLlm(null);
  }, [models, selected]);

  const current = selected ?? configured;
  // Before setup the server only reports its built-in default, which is not the user's model.
  if (!isSetUp || !current) return null;

  return (
    <div className="relative mb-0.5">
      {open && <div className="fixed inset-0 z-[9]" onClick={() => setOpen(false)} />}
      <ComposerModelTrigger
        model={current}
        icon={providerLogo(current)}
        open={open}
        aria-label="Chat model"
        onClick={() => setOpen((value) => !value)}
      />
      <ComposerMenu open={open} align="end">
        {models.map((name) => (
          <ComposerModelItem
            key={name}
            name={name}
            icon={providerLogo(name)}
            selected={name === current}
            onClick={() => {
              setSelectedLlm(name);
              setOpen(false);
            }}
          />
        ))}
      </ComposerMenu>
    </div>
  );
}
