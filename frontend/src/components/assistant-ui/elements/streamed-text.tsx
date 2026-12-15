"use client";

import { useMemo } from "react";
import { MarkdownText } from "./markdown-text";
import { StreamingText, type Segment } from "./streaming-text";

/**
 * A text part as plain words while it streams (`StreamingText`: the newest
 * words tinted, a caret at the end), then as markdown once it settles.
 * `StreamingText` has no markdown support, so the markdown only appears at
 * the end of the part and the layout shifts there.
 */
export function StreamedText({
  text,
  running,
}: {
  text: string;
  running: boolean;
}) {
  const segments = useMemo<Segment[]>(() => [{ text }], [text]);
  const count = useMemo(() => text.split(" ").length, [text]);

  if (!running) return <MarkdownText />;
  return (
    <StreamingText
      segments={segments}
      count={count}
      streaming
      className="max-w-none min-h-0"
    />
  );
}
