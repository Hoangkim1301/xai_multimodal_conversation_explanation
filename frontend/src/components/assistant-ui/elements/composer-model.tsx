"use client";

import type { ComponentProps, ReactNode } from "react";
import { CheckIcon, ChevronDownIcon } from "lucide-react";
import { cn } from "@/lib/utils";
import { field, floating } from "./surfaces";

// Trimmed from the registry's `composer.tsx` (elements-composer): only the model picker pieces.
// The registry's `ComposerMenu` also measures the composer to keep itself on screen
// (`useFitInComposer`); our picker sits on the left of a wide composer, so that is dropped.

export function ComposerMenu({
  open,
  align = "start",
  className,
  ...props
}: ComponentProps<"div"> & { open: boolean; align?: "start" | "end" }) {
  return (
    <div
      data-slot="composer-menu"
      data-open={open || undefined}
      className={cn(
        floating,
        "absolute bottom-full z-10 mb-2 flex max-h-72 w-72 max-w-[calc(100vw-2rem)] flex-col gap-0.5 overflow-y-auto rounded-2xl p-1.5",
        align === "start" ? "start-0 origin-bottom-left" : "end-0 origin-bottom-right",
        "transition-[opacity,scale] duration-200 ease-[cubic-bezier(0.23,1,0.32,1)] motion-reduce:transition-none",
        open ? "scale-100 opacity-100" : "pointer-events-none scale-[0.97] opacity-0",
        className,
      )}
      {...props}
    />
  );
}

export function ComposerModelTrigger({
  model,
  open,
  icon,
  className,
  ...props
}: Omit<ComponentProps<"button">, "children"> & { model: string; open: boolean; icon?: ReactNode }) {
  return (
    <button
      type="button"
      aria-expanded={open}
      data-slot="composer-model-trigger"
      className={cn(
        "border-border text-muted-foreground hover:bg-foreground/[0.06] hover:text-foreground/90 dark:hover:bg-foreground/[0.09] flex h-8 max-w-48 items-center gap-1.5 rounded-full border px-3 text-[12.5px] transition-colors",
        className,
      )}
      {...props}
    >
      {icon}
      <span className="truncate">{model}</span>
      <ChevronDownIcon className="size-3 shrink-0 opacity-60" />
    </button>
  );
}

export function ComposerModelItem({
  name,
  selected,
  icon,
  className,
  ...props
}: Omit<ComponentProps<"button">, "children"> & { name: string; selected: boolean; icon?: ReactNode }) {
  return (
    <button
      type="button"
      data-slot="composer-menu-item"
      data-active={selected || undefined}
      className={cn(
        "flex w-full items-center gap-2.5 rounded-[10px] px-2.5 py-2 text-[13.5px] transition-colors",
        selected ? field : "hover:bg-foreground/[0.04]",
        className,
      )}
      {...props}
    >
      {icon}
      <span className="flex-1 truncate text-start">{name}</span>
      <span className="flex w-4 justify-end">
        {selected && (
          <CheckIcon className="fade-in zoom-in-90 animate-in size-3.5 duration-200 motion-reduce:animate-none" />
        )}
      </span>
    </button>
  );
}
