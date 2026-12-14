import { useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import { MessagePrimitive, groupPartByType, useAuiState, useMessage } from "@assistant-ui/react";
import {
  AssistantActionBar,
  AssistantMessage as DefaultAssistantMessage,
  BranchPicker,
  MessagePart,
  useThreadConfig,
} from "@assistant-ui/react-ui";
import { getRunDuration, subscribeToRunDuration } from "../../lib/runDuration";
import { fetchLlmName } from "../../services/api";
import { formatDuration } from "../../utils/formatDuration";
import RunningIndicator from "./RunningIndicator";

const noop = () => {};

function parseToolResult(result) {
  if (typeof result === "object" && result !== null) return result;
  if (typeof result !== "string") return null;

  try {
    return JSON.parse(result);
  } catch {
    return null;
  }
}

function ModelUsedCard({ modelUsed }) {
  return (
    <div className="flex items-center gap-3 rounded-lg border border-indigo-100 bg-indigo-50/70 px-3 py-2 dark:border-indigo-800 dark:bg-indigo-950/40">
      <span
        className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md bg-indigo-600 text-xs font-bold text-white"
        aria-hidden="true"
      >
        ML
      </span>
      <div className="min-w-0">
        <p className="text-[10px] font-semibold uppercase tracking-wide text-indigo-500 dark:text-indigo-400">
          Model used for this result
        </p>
        <p className="truncate text-sm font-semibold text-slate-800 dark:text-slate-100">
          {modelUsed.name}
        </p>
        <p className="text-xs text-slate-500 dark:text-slate-400">
          {[modelUsed.modality, modelUsed.model_type].filter(Boolean).join(" · ")}
        </p>
      </div>
    </div>
  );
}

function ToolTrace({ part }) {
  const parsed = parseToolResult(part.result) ?? part.result;
  const resultText = typeof parsed === "string" ? parsed : JSON.stringify(parsed, null, 2);

  return (
    <details className="rounded-lg border border-slate-200 text-xs dark:border-slate-700">
      <summary className="cursor-pointer px-3 py-2 text-slate-500 dark:text-slate-400">
        Tool trace · <span className="font-mono">{part.toolName ?? "tool"}</span>
      </summary>
      <div className="space-y-2 px-3 pb-3">
        <p className="font-semibold text-slate-500 dark:text-slate-400">Arguments</p>
        <pre className="max-h-64 overflow-auto whitespace-pre-wrap">
          {JSON.stringify(part.args ?? {}, null, 2)}
        </pre>
        {part.result !== undefined && (
          <>
            <p className="font-semibold text-slate-500 dark:text-slate-400">Result</p>
            <pre className="max-h-64 overflow-auto whitespace-pre-wrap">{resultText}</pre>
          </>
        )}
      </div>
    </details>
  );
}

/**
 * A tool turn is saved as several assistant messages (one per model reply). This finds the
 * consecutive assistant messages around the current one, so the turn is drawn as one block:
 * the first message shows the whole trace and the tool cards, the later ones show the answer.
 */
function useTurn() {
  const index = useMessage((state) => state.index);
  const messages = useAuiState((s) => s.thread.messages);
  return useMemo(() => {
    let start = index;
    while (start > 0 && messages[start - 1]?.role === "assistant") start -= 1;
    let end = index;
    while (messages[end + 1]?.role === "assistant") end += 1;
    const turn = messages.slice(start, end + 1);
    return {
      parts: turn.flatMap((message) => message.content ?? []),
      lastId: turn[turn.length - 1]?.id,
      isFirst: start === index,
      isLast: end === index,
    };
  }, [messages, index]);
}

/** One box with the whole turn's reasoning and tool calls, in the order they happened. */
function TurnTrace({ parts, lastId }) {
  const live = useAuiState(
    (s) => s.thread.isRunning && s.thread.messages[s.thread.messages.length - 1]?.id === lastId,
  );
  // Opens when the run starts and is never closed by code; only the user closes it.
  const steps = parts.filter((part) => part.type === "reasoning" || part.type === "tool-call");
  const hasSteps = steps.length > 0;
  const detailsRef = useRef(null);
  useEffect(() => {
    // `hasSteps`: the box is not mounted until the first step arrives.
    if (live && hasSteps && detailsRef.current) detailsRef.current.open = true;
  }, [live, hasSteps]);

  if (!hasSteps) return null;
  const toolCount = steps.filter((part) => part.type === "tool-call").length;

  return (
    <details
      ref={detailsRef}
      className="mb-2 rounded-lg border border-slate-200 bg-slate-50/60 text-sm dark:border-slate-700 dark:bg-slate-900/40"
    >
      <summary className="cursor-pointer px-3 py-2 font-medium text-slate-600 dark:text-slate-300">
        Trace · {toolCount} tool {toolCount === 1 ? "call" : "calls"}
        {live ? " · running…" : ""}
      </summary>
      <div className="space-y-2 px-3 pb-3">
        {steps.map((part, index) =>
          part.type === "reasoning" ? (
            <div
              key={`reasoning-${index}`}
              className="whitespace-pre-wrap text-xs text-slate-500 dark:text-slate-400"
            >
              <p className="mb-1 font-semibold">Reasoning</p>
              {part.text}
            </div>
          ) : (
            <ToolTrace key={part.toolCallId ?? `tool-${index}`} part={part} />
          ),
        )}
      </div>
    </details>
  );
}

function isRefused(result) {
  const data = parseToolResult(result);
  return Boolean(data && (data.error || data.status === "not_executed"));
}

/** Registered tool cards (each with its model-used card) under the trace, above the answer. */
function TurnCards({ parts }) {
  const toolUIs = useAuiState((s) => s.tools.toolUIs);
  const cards = parts
    .filter((part) => part.type === "tool-call" && !isRefused(part.result))
    .map((part) => ({ part, Render: toolUIs?.[part.toolName]?.[0]?.render }))
    .filter((card) => card.Render);
  if (cards.length === 0) return null;

  return (
    <div className="space-y-2 py-1">
      {cards.map(({ part, Render }) => {
        const modelUsed = parseToolResult(part.result)?.model_used;
        return (
          <div key={part.toolCallId} className="space-y-2">
            {modelUsed ? <ModelUsedCard modelUsed={modelUsed} /> : null}
            <Render {...part} addResult={noop} resumeToolCall={noop} />
          </div>
        );
      })}
    </div>
  );
}

function AssistantReasoningContent({ components: componentsProp, ...rest }) {
  const { assistantMessage: { components = {} } = {} } = useThreadConfig();
  const Footer = components.Footer;
  const { parts, lastId, isFirst } = useTurn();

  return (
    <div
      className="aui-assistant-message-content !col-span-3 !col-start-1 !max-w-none"
      {...rest}
    >
      {isFirst ? <TurnTrace parts={parts} lastId={lastId} /> : null}
      {isFirst ? <TurnCards parts={parts} /> : null}
      <MessagePrimitive.GroupedParts groupBy={groupPartByType({})}>
        {({ part }) => {
          // Built-in running affordance (only emitted while the message is running).
          if (part.type === "indicator") return <RunningIndicator />;
          if (part.type !== "text") return null;
          const TextComponent = componentsProp?.Text ?? components.Text ?? MessagePart.Text;
          return <TextComponent />;
        }}
      </MessagePrimitive.GroupedParts>
      {Footer ? <Footer /> : null}
    </div>
  );
}

function AssistantMessageActions({ hidden }) {
  const [llmName, setLlmName] = useState(null);
  useEffect(() => {
    fetchLlmName().then(setLlmName);
  }, []);
  const messageId = useMessage((state) => state.id);
  const durationMs = useSyncExternalStore(subscribeToRunDuration, () =>
    getRunDuration(messageId),
  );
  const durationLabel = formatDuration(durationMs);

  if (hidden) return null;

  return (
    <div className="flex items-center gap-2">
      <AssistantActionBar />
      {llmName ? (
        <span
          className="text-xs text-slate-400 dark:text-slate-500"
          title={`Language model: ${llmName}`}
        >
          LLM: {llmName}
        </span>
      ) : null}
      {durationLabel ? (
        <span
          className="text-xs text-slate-400 dark:text-slate-500"
          title="Time from sending the question to the final answer"
        >
          Took {durationLabel}
        </span>
      ) : null}
    </div>
  );
}

function useTurnClass() {
  const index = useMessage((state) => state.index);
  const continues = useAuiState((s) => s.thread.messages[index - 1]?.role === "assistant");
  const continued = useAuiState((s) => s.thread.messages[index + 1]?.role === "assistant");
  const className = [continues && "aui-turn-continues", continued && "aui-turn-continued"]
    .filter(Boolean)
    .join(" ");
  return { className: className || undefined, continued };
}

export default function AssistantReasoningMessage() {
  const { className, continued } = useTurnClass();

  return (
    <DefaultAssistantMessage.Root className={className}>
      <AssistantReasoningContent />
      <BranchPicker />
      <AssistantMessageActions hidden={continued} />
    </DefaultAssistantMessage.Root>
  );
}
