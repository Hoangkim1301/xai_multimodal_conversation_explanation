import { RefreshCwIcon } from "lucide-react";
import { useLayoutEffect, useRef, useState } from "react";
import { getOverview } from "./factoryApi";
import MachineDetail from "./MachineDetail";
import ModelPage from "./ModelPage";
import OperationsPage from "./OperationsPage";
import { Status } from "./Panels";
import PlatformPage from "./PlatformPage";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "../ui/tabs";
import { FACTORY_MODEL_NAME, whyQuestion } from "./question";
import useFetch from "./useFetch";

const PAGES = [
  ["platform", "Data platform"],
  ["operations", "Operations"],
  ["model", "Model and agent"],
];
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
 * The factory pages. `onAsk(question)` opens a new chat with that message; `canAsk` is false while no
 * language model is connected.
 */
export default function FactoryDashboard({ models, canAsk, onAsk }) {
  const [page, setPage] = useState("platform");
  const [selected, setSelected] = useState(null);
  const [filters, setFilters] = useState({ line: "all", days: 90 });
  const [reloads, setReloads] = useState(0);
  const state = useFetch(
    (signal) => getOverview(filters, signal),
    `${filters.line}/${filters.days}/${reloads}`,
  );
  const { data } = state;

  // Another page or machine starts at the top, not where the last one was scrolled to.
  const scroller = useRef(null);
  useLayoutEffect(() => {
    scroller.current.scrollTop = 0;
  }, [page, selected]);

  const hasModel = models?.some((model) => model.name === FACTORY_MODEL_NAME);
  const ask = canAsk && hasModel ? (machine) => onAsk(whyQuestion(machine)) : null;
  const askHint = canAsk
    ? "Upload the failure model from data_pipeline/data/model/ in Settings, Models to ask."
    : "Connect a language model in Settings to ask.";

  return (
    <div ref={scroller} className="h-full overflow-y-auto">
      <Tabs
        value={page}
        onValueChange={(next) => {
          setPage(next);
          setSelected(null);
        }}
        className="mx-auto max-w-6xl gap-6 p-6"
      >
        <header className="flex flex-wrap items-end gap-x-6 gap-y-3 border-b border-border">
          <div className="pb-3">
            <h2 className="text-xl font-semibold text-foreground">Predictive maintenance</h2>
            <p className="text-xs text-muted-foreground">
              100 simulated machines{data && `, data until ${data.data_until.slice(0, 16)}`}
            </p>
          </div>
          <div className="flex items-center gap-2 pb-1 sm:ml-auto">
            <TabsList variant="line">
              {PAGES.map(([id, label]) => (
                <TabsTrigger key={id} value={id}>
                  {label}
                </TabsTrigger>
              ))}
            </TabsList>
            <button
              type="button"
              onClick={() => setReloads((n) => n + 1)}
              aria-label="Reload data"
              title="Reload data"
              className="rounded-md p-1.5 text-muted-foreground hover:bg-muted hover:text-foreground"
            >
              <RefreshCwIcon className="size-4" />
            </button>
          </div>
        </header>

        <TabsContent value="platform">
          <PlatformPage reloads={reloads} />
        </TabsContent>
        <TabsContent value="operations">
          {selected ? (
            <MachineDetail machine={selected} onBack={() => setSelected(null)} onAsk={ask} />
          ) : (
            <div className="space-y-6">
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
              <Status state={state} />
              {data && (
                <OperationsPage
                  data={data} filters={filters} reloads={reloads}
                  onSelect={setSelected} onAsk={ask} askHint={askHint}
                />
              )}
            </div>
          )}
        </TabsContent>
        <TabsContent value="model">
          <ModelPage reloads={reloads} machine={data?.machines[0]} onAsk={ask} askHint={askHint} />
        </TabsContent>
      </Tabs>
    </div>
  );
}
