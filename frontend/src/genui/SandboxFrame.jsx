import { useMemo } from "react";
import { useAui } from "@assistant-ui/react";
import { Widget } from "generative-frame/react";
import { createSandboxOptions } from "./sandboxOptions";

// Renders model-written HTML or SVG in an isolated frame (docs/adr/0010). Every feature that
// shows model code uses this component and no other, so the isolation exists once.
// `code` may still be growing while `streaming` is true; scripts run when it turns false.
export default function SandboxFrame({ code, streaming = false, className, maxHeight = 640 }) {
  const aui = useAui();
  const options = useMemo(
    () =>
      createSandboxOptions({
        ask: (message) => window.confirm(message),
        // A widget's prompt is added after any draft the user already has.
        setPrompt: (text) => {
          const draft = aui.composer.getState().text ?? "";
          aui.composer.setText(draft ? `${draft}\n${text}` : text);
        },
      }),
    [aui],
  );
  return (
    <Widget
      code={code}
      streaming={streaming}
      className={className}
      maxHeight={maxHeight}
      {...options}
    />
  );
}
