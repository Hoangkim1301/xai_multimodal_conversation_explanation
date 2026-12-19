"use client";

import type { ComponentProps } from "react";
import { cn } from "@/lib/utils";
import { floating, ghostButton, mono } from "./surfaces";

// Trimmed from the registry's `composer.tsx` (elements-composer): only `ComposerContext`.
// The registry version takes its numbers in thousands. This one takes tokens, and `system` and
// `tools` are estimates from the backend (the server reports only a total), marked with "~".

export type ContextUsage = { system: number; tools: number; messages: number; tokens: number };

/** 950 -> "950", 12300 -> "12.3k", 256000 -> "256k". */
export function formatTokens(tokens: number): string {
  if (tokens < 1000) return String(Math.round(tokens));
  const thousands = tokens / 1000;
  return `${thousands >= 100 ? Math.round(thousands) : Number(thousands.toFixed(1))}k`;
}

export function ComposerContext({
  usage,
  total,
  className,
  ...props
}: Omit<ComponentProps<"div">, "children"> & { usage: ContextUsage; total: number }) {
  const fraction = total === 0 ? 0 : Math.min(Math.max(usage.tokens / total, 0), 1);
  const warn = fraction > 0.85;
  const circumference = 2 * Math.PI * 6;
  const segments = [
    { label: "System prompt", value: usage.system, estimate: true, className: "bg-foreground/25" },
    { label: "Tools", value: usage.tools, estimate: true, className: "bg-foreground/45" },
    { label: "Messages", value: usage.messages, estimate: false, className: "bg-foreground/80" },
  ].filter((segment) => segment.value > 0);

  return (
    <div
      data-slot="composer-context"
      className={cn("group/ctx relative", className)}
      {...props}
    >
      <div
        className={cn(
          floating,
          "absolute end-0 bottom-full z-10 mb-2 flex w-60 origin-bottom-right flex-col gap-3.5 rounded-2xl p-4",
          "transition-[opacity,scale] duration-200 ease-[cubic-bezier(0.23,1,0.32,1)] motion-reduce:transition-none",
          "pointer-events-none scale-[0.97] opacity-0",
          "group-hover/ctx:pointer-events-auto group-hover/ctx:scale-100 group-hover/ctx:opacity-100",
          "group-focus-within/ctx:pointer-events-auto group-focus-within/ctx:scale-100 group-focus-within/ctx:opacity-100",
        )}
      >
        <div className="flex items-baseline justify-between">
          <p className="text-[13.5px] font-medium">Context</p>
          <p
            className={cn(
              mono,
              "tabular-nums",
              warn ? "text-red-500 dark:text-red-400" : "text-muted-foreground",
            )}
          >
            {`${Math.round(fraction * 100)}%`}
          </p>
        </div>
        <div className="bg-foreground/[0.06] inset-ring-border flex h-[5px] w-full gap-px overflow-hidden rounded-full inset-ring forced-colors:border">
          {segments.map((segment) => (
            <span
              key={segment.label}
              className={cn(
                "h-full transition-[width] duration-700 forced-color-adjust-none motion-reduce:transition-none",
                segment.className,
              )}
              style={{ width: `${total === 0 ? 0 : (segment.value / total) * 100}%` }}
            />
          ))}
        </div>
        <div className="flex flex-col gap-2">
          {segments.map((segment) => (
            <div
              key={segment.label}
              className="text-muted-foreground flex items-center gap-2.5 text-[13px]"
            >
              <span
                aria-hidden
                className={cn(
                  "size-1.5 rounded-full forced-color-adjust-none",
                  segment.className,
                )}
              />
              <span className="flex-1">{segment.label}</span>
              <span className={cn(mono, "text-muted-foreground tabular-nums")}>
                {`${segment.estimate ? "~" : ""}${formatTokens(segment.value)}`}
              </span>
            </div>
          ))}
        </div>
        <div className="bg-foreground/[0.06] h-px" />
        <div className="text-muted-foreground flex items-center justify-between text-[13px]">
          <span>Total</span>
          <span className={cn(mono, "text-muted-foreground tabular-nums")}>
            {`${formatTokens(usage.tokens)} / ${formatTokens(total)}`}
          </span>
        </div>
      </div>
      <button
        type="button"
        aria-label="Context usage"
        className={cn(ghostButton, "size-8", warn && "text-red-500 dark:text-red-400")}
      >
        <svg viewBox="0 0 16 16" className="size-4 -rotate-90" aria-hidden>
          <circle cx="8" cy="8" r="6" fill="none" strokeWidth="2.5" className="stroke-border" />
          <circle
            cx="8"
            cy="8"
            r="6"
            fill="none"
            strokeWidth="2.5"
            strokeLinecap="round"
            className="stroke-current transition-[stroke-dashoffset] duration-700 motion-reduce:transition-none"
            strokeDasharray={circumference}
            strokeDashoffset={circumference * (1 - fraction)}
          />
        </svg>
      </button>
    </div>
  );
}
