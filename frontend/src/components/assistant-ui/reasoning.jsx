import { createContext, useCallback, useContext, useEffect, useRef, useState } from "react";
import { useScrollLock } from "@assistant-ui/react";
import MarkdownText from "../Chat/MarkdownText";

const ReasoningOpenContext = createContext(false);
const ReasoningToggleContext = createContext(() => {});

function ReasoningRoot({ streaming, defaultOpen = false, children }) {
  const ref = useRef(null);
  const [userOpen, setUserOpen] = useState(null);
  const lockScroll = useScrollLock(ref);

  const isOpen = userOpen ?? streaming ?? defaultOpen;
  const isAutoMode = userOpen === null;
  const isPreview = streaming && isOpen && isAutoMode;

  const prevStreaming = useRef(streaming);
  useEffect(() => {
    if (prevStreaming.current === streaming) return;
    prevStreaming.current = streaming;
    if (userOpen === null) lockScroll();
  }, [streaming, userOpen, lockScroll]);

  const toggle = useCallback(() => {
    lockScroll();
    setUserOpen((o) => !(o ?? streaming ?? defaultOpen));
  }, [lockScroll, streaming, defaultOpen]);

  return (
    <ReasoningOpenContext.Provider value={isOpen}>
      <ReasoningToggleContext.Provider value={toggle}>
        <div
          ref={ref}
          data-streaming={isPreview || undefined}
          className="mb-3 rounded-lg border border-slate-200 bg-slate-50 dark:border-slate-700 dark:bg-slate-900"
        >
          {typeof children === "function" ? children({ isOpen, isPreview }) : children}
        </div>
      </ReasoningToggleContext.Provider>
    </ReasoningOpenContext.Provider>
  );
}

function ReasoningTrigger({ active, children, ...props }) {
  const open = useContext(ReasoningOpenContext);
  const toggle = useContext(ReasoningToggleContext);

  return (
    <button
      type="button"
      onClick={toggle}
      data-state={open ? "open" : "closed"}
      className="flex w-full items-center justify-between rounded-t-lg px-4 py-3 text-left text-sm font-medium text-slate-700 transition-colors hover:bg-slate-100/50 dark:text-slate-200 dark:hover:bg-slate-800/50"
      {...props}
    >
      <span className="flex items-center gap-2">
        <svg className="size-4 shrink-0" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
          <path d="M12 2a10 10 0 1 0 10 10h-10V2Z" />
          <path d="M12 12 7 9l5 3 5-3-5-3Z" />
          <path d="M7 15v3a2 2 0 0 0 2 2h6a2 2 0 0 0 2-2v-3" />
        </svg>
        {children || <span>Reasoning</span>}
      </span>
      <svg
        className={`size-4 shrink-0 transition-transform duration-200 ${open ? "" : "-rotate-90"}`}
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
      >
        <path d="m6 9 6 6 6-6" />
      </svg>
    </button>
  );
}

function ReasoningContent({ children, ...props }) {
  const open = useContext(ReasoningOpenContext);

  if (!open) return null;

  return (
    <div
      data-state={open ? "open" : "closed"}
      className="border-t border-slate-200 dark:border-slate-700"
      {...props}
    >
      {children}
    </div>
  );
}

function ReasoningText({ children, className = "", ...props }) {
  return (
    <div
      className={`space-y-3 whitespace-pre-wrap px-4 py-3 text-sm leading-6 text-slate-600 dark:text-slate-300 ${className}`}
      {...props}
    >
      {children}
    </div>
  );
}

function ReasoningFade() {
  return null;
}

function Reasoning(props) {
  return <MarkdownText />;
}

export {
  Reasoning,
  ReasoningRoot,
  ReasoningTrigger,
  ReasoningContent,
  ReasoningText,
  ReasoningFade,
};
