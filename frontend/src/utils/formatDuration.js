/**
 * Formats an elapsed time in milliseconds for display in the chat footer.
 *
 *   850    -> "850 ms"
 *   4200   -> "4.2 s"
 *   65000  -> "1m 05s"
 */
export function formatDuration(ms) {
  if (!Number.isFinite(ms) || ms < 0) return null;
  if (ms < 1000) return `${Math.round(ms)} ms`;
  if (ms < 60_000) return `${(ms / 1000).toFixed(1)} s`;

  const totalSeconds = Math.round(ms / 1000);
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = String(totalSeconds % 60).padStart(2, "0");
  return `${minutes}m ${seconds}s`;
}
