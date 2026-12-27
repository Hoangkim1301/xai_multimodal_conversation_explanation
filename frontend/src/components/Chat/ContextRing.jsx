import { useEffect, useState, useSyncExternalStore } from "react";
import { useAuiState } from "@assistant-ui/react";
import {
  getContextTokens,
  getContextTokensVersion,
  subscribeToContextTokens,
} from "../../lib/contextUsage";
import { fetchContextWindow } from "../../services/api";
import { onLlmSetupSaved } from "../../services/setupApi";
import { latestUsage } from "../../utils/messageUsage";
import { ComposerContext } from "../assistant-ui/elements/composer-context";

/**
 * Context ring in the composer. Used = the tokens the LLM server reported for the newest
 * model call in this chat (prompt + answer, so the whole conversation so far), split into
 * system prompt and tools (both estimated by the backend) and messages (the rest). Window =
 * `LLM_CONTEXT_WINDOW` from `/api/health`: the server cannot be asked for it.
 */
export default function ContextRing() {
  const [windowSize, setWindowSize] = useState(null);
  useEffect(() => {
    const load = () => fetchContextWindow().then(setWindowSize);
    load();
    return onLlmSetupSaved(load);
  }, []);

  // Assistant message ids, oldest first, as one string so the selector result stays stable.
  const idList = useAuiState((s) =>
    s.thread.messages
      .filter((m) => m.role === "assistant")
      .map((m) => m.id)
      .join(","),
  );
  useSyncExternalStore(subscribeToContextTokens, getContextTokensVersion);
  const usage = latestUsage(idList ? idList.split(",") : [], getContextTokens());

  if (!windowSize) return null;
  return <ComposerContext usage={usage} total={windowSize} />;
}
