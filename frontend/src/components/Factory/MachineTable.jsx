const percent = (value) => `${(100 * value).toFixed(1)}%`;

export default function MachineTable({ machines, onSelect, onAsk }) {
  return (
    <div className="overflow-x-auto rounded-xl border border-border bg-card">
      <table className="w-full text-left text-xs">
        <thead className="border-b border-border text-muted-foreground">
          <tr>
            {["Machine", "Type", "Line", "Failure probability (24 h)", "Status", ""].map(
              (heading, index) => (
                <th key={index} scope="col" className="px-3 py-2 font-medium">
                  {heading}
                </th>
              ),
            )}
          </tr>
        </thead>
        <tbody>
          {machines.map((machine) => (
            <tr key={machine.machine_id} className="border-b border-border last:border-0">
              <td className="px-3 py-2">
                <button
                  type="button"
                  className="font-medium text-blue-600 hover:underline dark:text-blue-400"
                  onClick={() => onSelect(machine)}
                >
                  Machine {machine.machine_id}
                </button>
              </td>
              <td className="px-3 py-2">{machine.machine_model}</td>
              <td className="px-3 py-2">{machine.production_line}</td>
              <td className="px-3 py-2 tabular-nums">{percent(machine.failure_probability)}</td>
              <td className="px-3 py-2">
                {machine.prediction === "failure" ? (
                  <span className="font-medium text-red-600 dark:text-red-400">⚠ Check</span>
                ) : (
                  <span className="text-muted-foreground">✓ OK</span>
                )}
              </td>
              <td className="px-3 py-2 text-right">
                {onAsk && (
                  <button
                    type="button"
                    className="rounded-lg border border-input px-2 py-1 font-medium hover:border-blue-400 hover:text-blue-600"
                    onClick={() => onAsk(machine)}
                  >
                    Ask why
                  </button>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
