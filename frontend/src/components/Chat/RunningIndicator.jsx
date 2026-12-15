/** Bouncing dots shown while the agent is working. Motion is skipped for reduced-motion users. */
export default function RunningIndicator() {
  return (
    <div role="status" aria-label="Agent is responding" className="flex items-center gap-1 py-2">
      {[0, 150, 300].map((delay) => (
        <span
          key={delay}
          className="h-1.5 w-1.5 rounded-full bg-gray-400 motion-safe:animate-bounce dark:bg-gray-500"
          style={{ animationDelay: `${delay}ms` }}
        />
      ))}
    </div>
  );
}
