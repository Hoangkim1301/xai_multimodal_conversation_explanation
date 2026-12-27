import { useState } from "react";
import AlertsPanel from "./AlertsPanel";
import { ColumnChart } from "./Charts";
import { getOverview } from "./factoryApi";
import FloorMap from "./FloorMap";
import MachineDetail from "./MachineDetail";
import MachineTable from "./MachineTable";
import MaintenanceTab from "./MaintenanceTab";
import ModelTab from "./ModelTab";
import { Panel, Stat, Status } from "./Panels";
import PipelineTab from "./PipelineTab";
import { FACTORY_MODEL_NAME, whyQuestion } from "./question";
import useFetch from "./useFetch";

const TABS = [
  ["overview", "Overview"],
  ["machines", "Machines"],
  ["maintenance", "Maintenance"],
  ["pipeline", "Data pipeline"],
  ["model", "Model"],
];
const FILTERED_TABS = ["overview", "machines", "maintenance"];
const RANGES = [
  [30, "30 days"],
  [90, "90 days"],
  [365, "1 year"],
  [0, "All data"],
];

function Filter({ label, value, onChange, options }) {
  return (
    <label className="flex items-center gap-2 text-xs text-muted-foreground">
      {label}
      <select
        value={value}
        onChange={(event) => onChange(event.target.value)}
        className="rounded-lg border border-input bg-card px-2 py-1 text-foreground"
      >
        {options.map(([option, text]) => (
          <option key={option} value={option}>
            {text}
          </option>
        ))}
      </select>
    </label>
  );
}

/**
 * The factory page. `onAsk(question)` opens a new chat with that message; `canAsk` is false while no
 * language model is connected.
 */
export default function FactoryDashboard({ models, canAsk, onAsk }) {
  const [tab, setTab] = useState("overview");
  const [selected, setSelected] = useState(null);
  const [filters, setFilters] = useState({ line: "all", days: 90 });
  const [reloads, setReloads] = useState(0);
  const state = useFetch(
    (signal) => getOverview(filters, signal),
    `${filters.line}/${filters.days}/${reloads}`,
  );
  const { data } = state;

  const hasModel = models?.some((model) => model.name === FACTORY_MODEL_NAME);
  const ask = canAsk && hasModel ? (machine) => onAsk(whyQuestion(machine)) : null;
  const select = (machine) => {
    setSelected(machine);
    setTab("machines");
  };
  const rangeText = filters.days ? `last ${filters.days} days` : "all data";
  const kpis = data?.kpis;

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-6xl space-y-4 p-6">
        <header className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
          <h2 className="text-lg font-semibold text-foreground">Predictive maintenance</h2>
          <span className="rounded-full bg-amber-100 px-2 py-0.5 text-[11px] font-medium text-amber-800 dark:bg-amber-950 dark:text-amber-300">
            Simulated data
          </span>
          {data && <span className="text-xs text-muted-foreground">Data until {data.data_until}</span>}
          <button
            type="button"
            onClick={() => setReloads((n) => n + 1)}
            className="ml-auto text-xs text-muted-foreground hover:underline"
          >
            ↻ Reload
          </button>
        </header>

        <nav className="flex flex-wrap gap-1 border-b border-border">
          {TABS.map(([id, label]) => (
            <button
              key={id}
              type="button"
              aria-current={tab === id ? "page" : undefined}
              onClick={() => {
                setTab(id);
                setSelected(null);
              }}
              className={`-mb-px border-b-2 px-3 py-2 text-xs font-medium ${
                tab === id
                  ? "border-blue-600 text-foreground"
                  : "border-transparent text-muted-foreground hover:text-foreground"
              }`}
            >
              {label}
            </button>
          ))}
        </nav>

        {FILTERED_TABS.includes(tab) && !selected && (
          <div className="flex flex-wrap gap-4">
            <Filter
              label="Production line"
              value={filters.line}
              onChange={(line) => setFilters({ ...filters, line })}
              options={[["all", "All"], ...(data?.lines ?? []).map((line) => [line, line])]}
            />
            <Filter
              label="History"
              value={filters.days}
              onChange={(days) => setFilters({ ...filters, days: Number(days) })}
              options={RANGES}
            />
          </div>
        )}

        {tab !== "pipeline" && tab !== "model" && <Status state={state} />}
        {data && models && !hasModel && (
          <p role="status" className="rounded-xl border border-border bg-card p-3 text-xs text-muted-foreground">
            To use “Ask why”, upload <code>factory_failure_model.pkl</code> with its <code>metadata.json</code> and{" "}
            <code>training.csv</code> from <code>data_pipeline/data/model/</code> in Settings → Models.
          </p>
        )}

        {data && tab === "overview" && (
          <>
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <Stat label="Machines monitored" value={kpis.machines} />
              <Stat label="Machines to check now" value={kpis.at_risk} alert={kpis.at_risk > 0} note="latest scoring" />
              <Stat label="Component failures" value={kpis.failures} note={`${rangeText} · ${kpis.errors} errors`} />
              <Stat
                label="Parts replaced"
                value={kpis.replacements}
                note={`${kpis.replacements_after_failure} after a failure · ${rangeText}`}
              />
            </div>
            <Panel title="Shop floor" note="One tile per machine. Red: the model expects a failure within 24 hours.">
              <FloorMap machines={data.machines} onSelect={select} />
            </Panel>
            <div className="grid gap-3 lg:grid-cols-2">
              <Panel title="Failures per month">
                <ColumnChart
                  rows={data.failures_by_month}
                  labelKey="month"
                  series={[{ key: "failures", name: "failures", color: "blue" }]}
                />
              </Panel>
              <Panel title="Highest risk">
                <MachineTable machines={data.machines.slice(0, 5)} onSelect={select} onAsk={ask} />
              </Panel>
            </div>
            <AlertsPanel reloads={reloads} />
          </>
        )}

        {data && tab === "machines" && !selected && (
          <MachineTable machines={data.machines} onSelect={select} onAsk={ask} />
        )}
        {tab === "machines" && selected && (
          <MachineDetail machine={selected} onBack={() => setSelected(null)} onAsk={ask} />
        )}
        {tab === "maintenance" && <MaintenanceTab filters={filters} reloads={reloads} />}
        {tab === "pipeline" && <PipelineTab reloads={reloads} />}
        {tab === "model" && <ModelTab reloads={reloads} />}
      </div>
    </div>
  );
}
