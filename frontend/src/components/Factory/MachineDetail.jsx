import { useState } from "react";
import { Legend, MARKS, SensorChart } from "./Charts";
import { getHistory } from "./factoryApi";
import { Panel, Status } from "./Panels";
import useFetch from "./useFetch";

const SENSORS = [
  ["avg_vibration", "Vibration"],
  ["avg_rotate", "Rotation"],
  ["avg_volt", "Voltage"],
  ["avg_pressure", "Pressure"],
];

export default function MachineDetail({ machine, onBack, onAsk }) {
  const [days, setDays] = useState(90);
  const state = useFetch(
    (signal) => getHistory(machine.machine_id, days, signal),
    `${machine.machine_id}/${days}`,
  );
  // Data of the previously opened machine must not show under this one's title.
  const rows = state.data?.machine_id === machine.machine_id ? state.data.days : null;

  return (
    <section className="space-y-4">
      <div className="flex flex-wrap items-center gap-3">
        <button type="button" onClick={onBack} className="text-xs text-muted-foreground hover:underline">
          ← All machines
        </button>
        <h3 className="text-sm font-semibold">
          Machine {machine.machine_id} · {machine.machine_model} · line {machine.production_line}
        </h3>
        <label className="ml-auto flex items-center gap-2 text-xs text-muted-foreground">
          Sensor range
          <select
            value={days}
            onChange={(event) => setDays(Number(event.target.value))}
            className="rounded-lg border border-input bg-card px-2 py-1 text-foreground"
          >
            <option value={30}>30 days</option>
            <option value={90}>90 days</option>
            <option value={365}>1 year</option>
          </select>
        </label>
        {onAsk && (
          <button
            type="button"
            onClick={() => onAsk(machine)}
            className="rounded-lg bg-blue-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-blue-700"
          >
            Ask why
          </button>
        )}
      </div>
      <Status state={{ error: state.error, data: rows }} />
      {rows && (
        <>
          <Legend series={MARKS} />
          <div className="grid gap-3 md:grid-cols-2">
            {SENSORS.map(([key, title]) => (
              <Panel key={key} title={title} note="Daily average">
                <SensorChart rows={rows} valueKey={key} />
              </Panel>
            ))}
          </div>
        </>
      )}
    </section>
  );
}
