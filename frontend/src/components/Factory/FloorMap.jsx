/** Every machine as one tile, grouped by production line. */
export default function FloorMap({ machines, onSelect }) {
  const lines = [...new Set(machines.map((m) => m.production_line))].sort();
  return (
    <div className="space-y-3">
      {lines.map((line) => {
        const onLine = machines
          .filter((m) => m.production_line === line)
          .sort((a, b) => a.machine_id - b.machine_id);
        const flagged = onLine.filter((m) => m.prediction === "failure").length;
        return (
          <div key={line} className="flex gap-3">
            <div className="w-20 shrink-0 text-xs">
              <div className="font-medium">Line {line}</div>
              <div className={flagged ? "text-red-600 dark:text-red-400" : "text-muted-foreground"}>
                {flagged ? `${flagged} to check` : "all OK"}
              </div>
            </div>
            <div className="flex flex-1 flex-wrap gap-1">
              {onLine.map((machine) => {
                const check = machine.prediction === "failure";
                const risk = `${(100 * machine.failure_probability).toFixed(1)}%`;
                return (
                  <button
                    key={machine.machine_id}
                    type="button"
                    onClick={() => onSelect(machine)}
                    title={`Machine ${machine.machine_id}, ${machine.machine_model}, failure probability ${risk}`}
                    aria-label={`Machine ${machine.machine_id}, ${check ? "check" : "OK"}, ${risk}`}
                    className={`h-8 w-9 rounded-md border text-[11px] tabular-nums ${
                      check
                        ? "border-red-700 bg-red-600 font-semibold text-white"
                        : "border-border bg-muted text-muted-foreground hover:border-blue-500 hover:text-foreground"
                    }`}
                  >
                    {check ? `⚠${machine.machine_id}` : machine.machine_id}
                  </button>
                );
              })}
            </div>
          </div>
        );
      })}
    </div>
  );
}
