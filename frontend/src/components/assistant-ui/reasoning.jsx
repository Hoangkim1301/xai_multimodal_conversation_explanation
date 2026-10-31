import { useCallback, useEffect, useRef, useState } from "react";
import { useScrollLock } from "@assistant-ui/react";
import MarkdownText from "../Chat/MarkdownText";

/**
 * Collapsible group for a run's reasoning parts.
 *
 * Open while the run streams and closed afterwards. A manual toggle sticks.
 * The thread scroll is locked during a toggle so expanding does not jump the
 * list. AssistantUI 0.14 has no Reasoning element; the 0.15 element replaces
 * this once the line is upgradable (see frontend/AGENTS.md).
 */
function ReasoningDisclosure({ streaming, children }) {
  const ref = useRef(null);
  const lockScroll = useScrollLock(ref);
  const [userOpen, setUserOpen] = useState(null);
  const isOpen = userOpen ?? streaming;

  const prevStreaming = useRef(streaming);
  useEffect(() => {
    if (prevStreaming.current === streaming) return;
    prevStreaming.current = streaming;
    if (userOpen === null) lockScroll();
  }, [streaming, userOpen, lockScroll]);

  const toggle = useCallback(() => {
    lockScroll();
    setUserOpen(!isOpen);
  }, [isOpen, lockScroll]);

  return (
    <div
      ref={ref}
      className="mb-3 rounded-lg border border-slate-200 bg-slate-50 dark:border-slate-700 dark:bg-slate-900"
    >
      <button
        type="button"
        onClick={toggle}
        aria-expanded={isOpen}
        className="flex w-full items-center justify-between rounded-t-lg px-4 py-3 text-left text-sm font-medium text-slate-700 transition-colors hover:bg-slate-100/50 dark:text-slate-200 dark:hover:bg-slate-800/50"
      >
        <span className="flex items-center gap-2">
          <svg className="size-4 shrink-0" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <path d="M12 2a10 10 0 1 0 10 10h-10V2Z" />
            <path d="M12 12 7 9l5 3 5-3-5-3Z" />
            <path d="M7 15v3a2 2 0 0 0 2 2h6a2 2 0 0 0 2-2v-3" />
          </svg>
          <span>Reasoning</span>
        </span>
        <svg
          className={`size-4 shrink-0 transition-transform duration-200 ${isOpen ? "" : "-rotate-90"}`}
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
          strokeLinecap="round"
          strokeLinejoin="round"
          aria-hidden="true"
        >
          <path d="m6 9 6 6 6-6" />
        </svg>
      </button>
      {isOpen ? (
        <div className="space-y-3 whitespace-pre-wrap border-t border-slate-200 px-4 py-3 text-sm leading-6 text-slate-600 dark:border-slate-700 dark:text-slate-300">
          {children}
        </div>
      ) : null}
    </div>
  );
}

function Reasoning() {
  return <MarkdownText />;
}

export { Reasoning, ReasoningDisclosure };
